//! Pointer values end to end.
//!
//! - Compares of device pointers are compares of Metal addresses: two pointers into one slot by
//!   their offsets, any other pair by `SlotGuestBase` plus displacement (a `u64`), so two
//!   parameters bound to one buffer compare equal, an unbound
//!   (`nil`) parameter compares equal to null, and a loaded pointer compares with a parameter by
//!   address.
//! - `null`, `undef`, and `poison` pointers are the null root: as a `select` side, a phi's
//!   incoming value, a GEP base, or an access's pointer, narrow or wide.
//! - Pointers into one constant global compare by their offsets.
//! - A pointer that is either a program-scope table or a parameter, chosen in branches, and one
//!   that is either a table or a pointer loaded from memory, chosen in branches or by a `select`,
//!   read the one chosen; the second gives the table an address, the pipeline's data's.
//! - A static pointer converts to, and is stored as, its Metal address; stored volatile, its words
//!   are volatile stores.
//! - A pointer at a run-time displacement lies on either side of its slot's address, and one proven
//!   not to lie before it, by its extensions, masks, shifts and loop steps, at or after it.
//!
//! Every module passes L3 on the tested profiles and runs on the CPU interpreter. `llvm-as`
//! assembles the kernels; without it the tests skip visibly.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::budget::SPIRV_WORDS;
use crate::device::profile::DeviceProfile;
use crate::error::Error;
use crate::library::FunctionConstantValues;
use crate::lower::access::pointer::{Addr, PointerValue};
use crate::lower::access::AccessStrategy;
use crate::lower::select::{LowerInputs, Plan};
use crate::lower::strategy::Strategy;
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::interface::{BufferForm, PushLoc};
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    compile, link_and_validate, llvm_assemble, meter, typed_module_with, AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Order, Resources};
use crate::spirv::ir::{Inst, StorageClass, Type, TypedModule};

use super::engine_word_phases::{bounds_word, slot_word};
use super::identity_harness::with_constants;

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

const fn slot_guest(i: u64) -> u64 {
    0x0000_0001_0000_0000 + i * 0x1_0000
}

/// Committed profile `stem`.
fn profile(stem: &str) -> DeviceProfile {
    crate::pipeline::testing::profile(stem).expect(stem)
}

/// A device that reaches a kernel's buffers at their addresses, and one that binds them.
fn profiles() -> Vec<(String, DeviceProfile)> {
    ["moltenvk-m3", "amd-780m-hawkpoint-radv"]
        .into_iter()
        .map(|stem| (stem.to_owned(), profile(stem)))
        .collect()
}

fn assemble(name: &str, text: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-pointer-values-{}-{}-{name}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch");
    let ll = dir.join("k.ll");
    std::fs::write(&ll, format!("{HEADER}{text}")).expect("write");
    let r = llvm_assemble(&ll);
    let _ = std::fs::remove_dir_all(&dir);
    match r {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}\n{text}"),
    }
}

/// Kernel metadata for `name`: `buffers` read-write `device` buffers of element type `uint`,
/// then the thread's index in its threadgroup.
fn meta(name: &str, buffers: u32) -> String {
    let mut s = format!(
        "!air.kernel = !{{!0}}\n!air.version = !{{!90}}\n!air.language_version = !{{!91}}\n\
         !0 = !{{ptr @{name}, !1, !2}}\n!1 = !{{}}\n!2 = !{{"
    );
    let args: Vec<String> = (0..=buffers).map(|i| format!("!{}", 10 + i)).collect();
    s.push_str(&args.join(", "));
    s.push_str("}\n");
    for i in 0..buffers {
        s.push_str(&format!(
            "!{} = !{{i32 {i}, !\"air.buffer\", !\"air.location_index\", i32 {i}, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b{i}\"}}\n",
            10 + i
        ));
    }
    s.push_str(&format!(
        "!{} = !{{i32 {buffers}, !\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}}\n\
         !90 = !{{i32 2, i32 8, i32 0}}\n!91 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n",
        10 + buffers
    ));
    s
}

/// A kernel `name(b0, .., b{buffers-1}, t)` whose entry block is `body` (which may open more
/// blocks and must end in a terminator-free block), with module-scope `globals`.
fn kernel(name: &str, buffers: u32, body: &str, globals: &str) -> String {
    let params: Vec<String> = (0..buffers)
        .map(|i| format!("ptr addrspace(1) noundef \"air-buffer-no-alias\" %b{i}"))
        .collect();
    format!(
        "{globals}\ndefine void @{name}({}, i32 %t) {{\nentry:\n{body}  ret void\n}}\n\n{}",
        params.join(", "),
        meta(name, buffers)
    )
}

fn kslot(index: u32) -> ResourceSlot {
    ResourceSlot {
        stage: Stage::Kernel,
        kind: ResourceKind::Buffer,
        index,
    }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn le_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The zero range's address: 16 bytes of zeros that a checked load outside its slot reads.
const ZERO: u64 = 0x7_0000_0000;

/// The resources of `plan` over `slots` for `threads` invocations in one threadgroup, under the
/// identity domains: `[[buffer(i)]]` at device address `guest(i)`, its Metal address (0 for a
/// `nil` one, which no buffer holds; a slot whose bytes would overlap an earlier slot's, such as
/// one bound to the same buffer, is reached only through that earlier one), its `SlotGuestBase`
/// the word of that address and its `SlotBounds` its length. The buffers the run's output lists
/// are the slots, then the zero range.
fn resources(
    plan: &Plan,
    slots: &[Vec<u8>],
    threads: u32,
    guest: &dyn Fn(usize) -> u64,
) -> Resources {
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([threads, 1, 1]));
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{:?} spilled to the ArgumentTable", f.field);
        };
        let at = offset as usize;
        let bytes = match f.field {
            PushField::SlotBindOffset(_) | PushField::DispatchRegion => vec![0; f.size as usize],
            PushField::SlotGuestBase(s) => {
                slot_word(guest(s.index as usize)).to_le_bytes().to_vec()
            }
            PushField::SlotBounds(s) => bounds_word(slots[s.index as usize].len(), 0).to_vec(),
            PushField::ZeroAddress => ZERO.to_le_bytes().to_vec(),
            // `identity_harness::with_constants` maps the bytes.
            PushField::ConstantDataAddress => vec![0; 8],
            other => panic!("unexpected push field {other:?}"),
        };
        push[at..at + bytes.len()].copy_from_slice(&bytes);
    }
    let mut held: Vec<(u64, u64)> = Vec::new();
    let mut buffers: Vec<Buffer> = (slots.iter().enumerate())
        .map(|(i, b)| {
            let (start, end) = (guest(i), guest(i) + b.len() as u64);
            let free = start != 0 && held.iter().all(|&(s, e)| end <= s || e <= start);
            if free {
                held.push((start, end));
            }
            Buffer {
                slot: Some(kslot(i as u32)),
                address: free.then_some(start),
                bytes: b.clone(),
            }
        })
        .collect();
    buffers.push(Buffer {
        slot: None,
        address: Some(ZERO),
        bytes: vec![0; 16],
    });
    Resources {
        buffers,
        push,
        spec,
    }
}

/// Compile entry `entry` of `bc` for `p`, pass L3, and return the plan and the typed module the
/// interpreter runs.
fn checked(bc: &[u8], entry: &str, p: &DeviceProfile, what: &str) -> (Plan, TypedModule) {
    let inputs = LowerInputs::new();
    let a = compile_bitcode(
        bc,
        EntryRef::Name(entry),
        &FunctionConstantValues::defaults(),
        p,
        &inputs,
        &mut meter(),
        SPIRV_WORDS,
    )
    .unwrap_or_else(|e| panic!("{what}: {e}"));
    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
    let (plan, m) = typed_module_with(bc, entry, p, &inputs).expect("module");
    (plan, m)
}

/// Run `m` in both scheduling orders: each order's output buffers.
fn run_orders(m: &TypedModule, res: &Resources, what: &str) -> Vec<Vec<Vec<u8>>> {
    [Order::Forward, Order::Reverse]
        .into_iter()
        .map(|order| {
            let cfg = Config {
                order,
                ..Config::default()
            };
            run(m, &cfg, res.clone())
                .unwrap_or_else(|e| panic!("{what} {order:?}: {e}"))
                .buffers
        })
        .collect()
}

/// The uses of the strategies whose census name starts with `prefix`.
fn uses(plan: &Plan, prefix: &str) -> u32 {
    plan.census()
        .iter()
        .filter(|(k, _)| k.starts_with(prefix))
        .map(|(_, (n, _))| *n)
        .sum()
}

/// Thread `t` compares pointers and stores each result (0 or 1) at `b0[8t + k]`: `p = b1 + t`
/// and `q = b1 + (t & ~1)` (one slot: equal for an even `t`, `p > q` for an odd one), `b1` with
/// `b2` for equality and order, `b2` (which nothing accesses) and `p` with null, and `b1 + 4`
/// with `b2 + 4` (a displacement that carries into the high word of a guest base near 2³²).
const COMPARE_BODY: &str = "  %h = lshr i32 %t, 1
  %e = shl i32 %h, 1
  %p = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %t
  %q = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %e
  %v = load i32, ptr addrspace(1) %p, align 4
  %c0 = icmp eq ptr addrspace(1) %p, %q
  %c1 = icmp ugt ptr addrspace(1) %p, %q
  %c2 = icmp eq ptr addrspace(1) %b1, %b2
  %c3 = icmp ult ptr addrspace(1) %b1, %b2
  %c4 = icmp eq ptr addrspace(1) %b2, null
  %c5 = icmp ne ptr addrspace(1) %p, null
  %b14 = getelementptr inbounds i8, ptr addrspace(1) %b1, i64 4
  %b24 = getelementptr inbounds i8, ptr addrspace(1) %b2, i64 4
  %c6 = icmp uge ptr addrspace(1) %b14, %b24
  %c7 = icmp sle ptr addrspace(1) %b14, %b24
  %base = shl i32 %t, 3
  %r0 = zext i1 %c0 to i32
  %o0 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %base
  store i32 %r0, ptr addrspace(1) %o0, align 4
  %i1 = add i32 %base, 1
  %r1 = zext i1 %c1 to i32
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i1
  store i32 %r1, ptr addrspace(1) %o1, align 4
  %i2 = add i32 %base, 2
  %r2 = zext i1 %c2 to i32
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i2
  store i32 %r2, ptr addrspace(1) %o2, align 4
  %i3 = add i32 %base, 3
  %r3 = zext i1 %c3 to i32
  %o3 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i3
  store i32 %r3, ptr addrspace(1) %o3, align 4
  %i4 = add i32 %base, 4
  %r4 = zext i1 %c4 to i32
  %o4 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i4
  store i32 %r4, ptr addrspace(1) %o4, align 4
  %i5 = add i32 %base, 5
  %r5 = zext i1 %c5 to i32
  %o5 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i5
  store i32 %r5, ptr addrspace(1) %o5, align 4
  %i6 = add i32 %base, 6
  %r6 = zext i1 %c6 to i32
  %o6 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i6
  store i32 %r6, ptr addrspace(1) %o6, align 4
  %i7 = add i32 %base, 7
  %r7 = zext i1 %c7 to i32
  %o7 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i7
  store i32 %r7, ptr addrspace(1) %o7, align 4
";

/// Compares of static pointers are compares of Metal addresses. Two pointers into one slot compare
/// their offsets (no guest base); two slots compare `SlotGuestBase` plus displacement, so two
/// parameters bound to one buffer are equal, a `nil` (unbound, guest base 0) one is null, and the
/// order of two bases that differ only in the high word (or whose displacement carries into it) is
/// exact.
#[test]
fn static_pointer_compares_are_metal_address_compares() {
    const N: u32 = 8;
    let Some(bc) = assemble("compare", &kernel("compare", 3, COMPARE_BODY, "")) else {
        return;
    };
    // (name, guest base of b1, of b2)
    let cases: [(&str, u64, u64); 5] = [
        ("distinct", slot_guest(1), slot_guest(2)),
        ("aliased", slot_guest(1), slot_guest(1)),
        ("b2 nil", slot_guest(1), 0),
        ("high words", 0x2_0000_0000, 0x1_FFFF_FFF0),
        ("carry", 0x1_FFFF_FFFC, 0x2_0000_0000),
    ];
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "compare", &p, &what);
        assert_eq!(uses(&plan, "access.pointer.compare_offsets"), 2, "{what}");
        assert_eq!(uses(&plan, "access.pointer.compare_addresses"), 6, "{what}");
        for (case, g1, g2) in cases {
            let slots = vec![
                vec![0xEE; 32 * N as usize],
                vec![0; 4 * N as usize],
                vec![0; 16],
            ];
            let guest = |i: usize| match i {
                1 => g1,
                2 => g2,
                _ => slot_guest(i as u64),
            };
            let res = resources(&plan, &slots, N, &guest);
            let (a, b) = (g1 + 4, g2 + 4);
            for out in run_orders(&m, &res, &format!("{what} {case}")) {
                let w = words(&out[0]);
                for t in 0..N as usize {
                    let want = [
                        u32::from(t % 2 == 0),
                        u32::from(t % 2 == 1),
                        u32::from(g1 == g2),
                        u32::from(g1 < g2),
                        u32::from(g2 == 0),
                        1,
                        u32::from(a >= b),
                        u32::from((a as i64) <= (b as i64)),
                    ];
                    assert_eq!(&w[8 * t..8 * t + 8], &want, "{what} {case}: thread {t}");
                }
            }
        }
    }
}

/// A pointer whose offset range the analysis does not bound lies within 2³¹ bytes of its slot's
/// address, before it or after it. `b1`'s only access is `b1[16]` (the window `[64, 68)`); `p = b1 +
/// x` for a loaded `x`, negative too, compares below it (`p < b1 + 64` exactly when `x < 16`, which
/// the window's span alone would get wrong) and against `b2` by address.
#[test]
fn an_unbounded_pointer_lies_on_either_side_of_its_slots_address() {
    let body = "  %x = load i32, ptr addrspace(1) %b0, align 4
  %p = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %x
  %q = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 16
  %v = load i32, ptr addrspace(1) %q, align 4
  %lt = icmp ult ptr addrspace(1) %p, %q
  %ge = icmp uge ptr addrspace(1) %p, %b2
  %r1 = zext i1 %lt to i32
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 1
  store i32 %r1, ptr addrspace(1) %o1, align 4
  %r2 = zext i1 %ge to i32
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 2
  store i32 %r2, ptr addrspace(1) %o2, align 4
  %o3 = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 3
  store i32 %v, ptr addrspace(1) %o3, align 4
";
    let Some(bc) = assemble("span", &kernel("span", 3, body, "")) else {
        return;
    };
    let gap = slot_guest(2) - slot_guest(1);
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "span", &p, &what);
        assert_eq!(uses(&plan, "access.pointer.compare_offsets"), 1, "{what}");
        assert_eq!(uses(&plan, "access.pointer.compare_addresses"), 1, "{what}");
        for x in [
            0u32,
            1,
            15,
            16,
            17,
            1000,
            (gap / 4) as u32 - 1,
            (gap / 4) as u32,
            // -1, and the fewest and the most words a buffer of 2 GiB holds before and after.
            u32::MAX,
            (1 - (1i32 << 29)) as u32,
            (1 << 29) - 1,
        ] {
            let b1: Vec<u32> = (0..32).map(|i| 100 + i).collect();
            let slots = vec![le_words(&[x, 0, 0, 0]), le_words(&b1), vec![0; 16]];
            let res = resources(&plan, &slots, 1, &|i| slot_guest(i as u64));
            for out in run_orders(&m, &res, &format!("{what} x={x}")) {
                let want = [
                    x,
                    u32::from((x as i32) < 16),
                    u32::from(i64::from(x as i32) * 4 >= gap as i64),
                    116,
                ];
                assert_eq!(words(&out[0]), want, "{what}: x = {x}");
            }
        }
    }
}

/// Two pointers `b1 + d` and `b1 + e` for loaded, signed `d` and `e`, before their slot's address
/// and after it: each is stored as, and converts to, its Metal address (the guest base
/// `0x2_0000_0010` makes a displacement below -16 borrow from the high word), and the first compares
/// with the second and with `b2`, bound 16 bytes before `b1`, as their addresses do.
#[test]
fn a_pointer_before_its_slots_address_keeps_its_metal_address() {
    let body = "  %d = load i32, ptr addrspace(1) %b0, align 4
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 1
  %e = load i32, ptr addrspace(1) %q1, align 4
  %d64 = sext i32 %d to i64
  %e64 = sext i32 %e to i64
  %p = getelementptr inbounds i8, ptr addrspace(1) %b1, i64 %d64
  %q = getelementptr inbounds i8, ptr addrspace(1) %b1, i64 %e64
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 2
  store ptr addrspace(1) %p, ptr addrspace(1) %o2, align 8
  %g = ptrtoint ptr addrspace(1) %q to i64
  %o4 = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 4
  store i64 %g, ptr addrspace(1) %o4, align 8
  %lt = icmp ult ptr addrspace(1) %p, %q
  %r6 = zext i1 %lt to i32
  %o6 = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 6
  store i32 %r6, ptr addrspace(1) %o6, align 4
  %lo = icmp ult ptr addrspace(1) %p, %b2
  %r7 = zext i1 %lo to i32
  %o7 = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 7
  store i32 %r7, ptr addrspace(1) %o7, align 4
";
    let Some(bc) = assemble("before", &kernel("before", 3, body, "")) else {
        return;
    };
    const G1: u64 = 0x2_0000_0010;
    let guest = |i: usize| match i {
        1 => G1,
        2 => G1 - 16,
        _ => slot_guest(i as u64),
    };
    let farthest = -i32::MAX;
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "before", &p, &what);
        for (d, e) in [
            (0i32, 0i32),
            (-4, 0),
            (0, -4),
            (-64, -32),
            (-32, -64),
            (-16, 40),
            (40, -20),
            (farthest, i32::MAX),
            (i32::MAX, farthest),
        ] {
            let slots = vec![
                le_words(&[d as u32, e as u32, 0, 0, 0, 0, 0, 0]),
                vec![0; 16],
                vec![0; 16],
            ];
            let res = resources(&plan, &slots, 1, &guest);
            let at = |x: i32| G1.strict_add_signed(i64::from(x));
            let mut want = le_words(&[d as u32, e as u32]);
            want.extend_from_slice(&at(d).to_le_bytes());
            want.extend_from_slice(&at(e).to_le_bytes());
            want.extend(le_words(&[u32::from(d < e), u32::from(at(d) < G1 - 16)]));
            for out in run_orders(&m, &res, &format!("{what} d={d} e={e}")) {
                assert_eq!(words(&out[0]), words(&want), "{what}: d = {d}, e = {e}");
            }
        }
    }
}

/// The start of the span each stored pointer's displacement is taken in: the bound address where
/// the pointer is proven not to lie before it, `NEAREST` bytes from it where it is not.
#[test]
fn a_pointer_proven_not_to_lie_before_its_slots_address_is_displaced_from_it() {
    const NEAREST: i64 = 1 - (1 << 31);
    let one = |index: &str| {
        format!(
            "  %x = load i32, ptr addrspace(1) %b1, align 4
  %y = load i32, ptr addrspace(1) %b2, align 4
{index}  %p = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %i
  store ptr addrspace(1) %p, ptr addrspace(1) %b0, align 8
"
        )
    };
    let walk = |start: &str, step: i64| {
        format!(
            "  %x = load i32, ptr addrspace(1) %b2, align 4
  %i = {start} i32 %x to i64
  %first = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %i
  br label %loop
loop:
  %c = phi ptr addrspace(1) [ %first, %entry ], [ %n, %loop ]
  %k = phi i32 [ 0, %entry ], [ %k1, %loop ]
  %k1 = add i32 %k, 1
  %n = getelementptr inbounds i32, ptr addrspace(1) %c, i64 {step}
  %more = icmp ult i32 %k1, %x
  br i1 %more, label %loop, label %done
done:
  store ptr addrspace(1) %c, ptr addrspace(1) %b0, align 8
"
        )
    };
    let cases = [
        ("zext", one("  %i = zext i32 %x to i64\n"), 0),
        ("sext", one("  %i = sext i32 %x to i64\n"), NEAREST),
        (
            "sext of a mask",
            one("  %a = and i32 %x, 255\n  %i = sext i32 %a to i64\n"),
            0,
        ),
        (
            "sext of an unsigned shift",
            one("  %a = lshr i32 %x, 1\n  %i = sext i32 %a to i64\n"),
            0,
        ),
        (
            "scaled and summed",
            one("  %a = zext i32 %x to i64\n  %b = zext i32 %y to i64\n  %c = shl i64 %a, 2\n  %i = add i64 %c, %b\n"),
            0,
        ),
        (
            "a difference",
            one("  %a = zext i32 %x to i64\n  %b = zext i32 %y to i64\n  %i = sub i64 %a, %b\n"),
            NEAREST,
        ),
        (
            "back by a constant",
            one("  %a = zext i32 %x to i64\n  %q = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %a\n  %i = add i64 0, -1\n")
                .replace("%b1, i64 %i", "%q, i64 -1"),
            NEAREST,
        ),
        (
            "a select of the two",
            one("  %a = zext i32 %x to i64\n  %s = icmp eq i32 %x, %y\n  %q = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %a\n  %r = select i1 %s, ptr addrspace(1) %q, ptr addrspace(1) %b1\n  %i = zext i32 %y to i64\n")
                .replace("%b1, i64 %i", "%r, i64 %i"),
            0,
        ),
        ("a loop forward", walk("zext", 1), 0),
        ("a loop backward", walk("zext", -1), NEAREST),
        ("a loop from a signed start", walk("sext", 1), NEAREST),
    ];
    for (case, body, want) in &cases {
        let Some(bc) = assemble("proven", &kernel("proven", 3, body, "")) else {
            return;
        };
        for (what, p) in profiles() {
            let (plan, _) = checked(&bc, "proven", &p, &format!("{what}: {case}"));
            let starts: Vec<i64> = (plan.strategy.iter().flatten())
                .filter_map(|s| match s {
                    Strategy::Access(AccessStrategy::Value(PointerValue::StorePointer {
                        value: Addr::Static(a),
                        ..
                    })) => Some(a.start),
                    _ => None,
                })
                .collect();
            assert_eq!(starts, [*want], "{what}: {case}");
        }
    }
}

/// Null constants as a `select` side, a phi's incoming value, a GEP base, and an access's
/// pointer (device and constant), each through the null root.
const NULL_BODY: &str = "  %lo = icmp ult i32 %t, 4
  %pa = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %t
  %s = select i1 %lo, ptr addrspace(1) %pa, ptr addrspace(1) null
  %sv = load i32, ptr addrspace(1) %s, align 4
  %sn = icmp eq ptr addrspace(1) %s, null
  %n16 = getelementptr inbounds i8, ptr addrspace(1) null, i64 16
  %nv = load i32, ptr addrspace(1) %n16, align 4
  store i32 7, ptr addrspace(1) %n16, align 4
  %cv = load i32, ptr addrspace(2) null, align 4
  %cg = getelementptr inbounds i32, ptr addrspace(2) null, i64 3
  %cgv = load i32, ptr addrspace(2) %cg, align 4
  %u = select i1 %lo, ptr addrspace(1) undef, ptr addrspace(1) %pa
  %uv = load i32, ptr addrspace(1) %u, align 4
  %t16 = add i32 %t, 16
  %pw = getelementptr inbounds i32, ptr addrspace(1) %b2, i32 %t16
  %w = select i1 %lo, ptr addrspace(1) poison, ptr addrspace(1) %pw
  %wv = select i1 %lo, i32 9, i32 %t
  store i32 %wv, ptr addrspace(1) %w, align 4
  %odd = trunc i32 %t to i1
  br i1 %odd, label %a, label %m
a:
  %t8 = add i32 %t, 8
  %qa = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %t8
  br label %m
m:
  %ph = phi ptr addrspace(1) [ %qa, %a ], [ null, %entry ]
  %pv = load i32, ptr addrspace(1) %ph, align 4
  %pn = icmp eq ptr addrspace(1) %ph, null
  %base = shl i32 %t, 3
  %o0 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %base
  store i32 %sv, ptr addrspace(1) %o0, align 4
  %i1 = add i32 %base, 1
  %r1 = zext i1 %sn to i32
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i1
  store i32 %r1, ptr addrspace(1) %o1, align 4
  %i2 = add i32 %base, 2
  %sum = add i32 %nv, %cv
  %sum2 = add i32 %sum, %cgv
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i2
  store i32 %sum2, ptr addrspace(1) %o2, align 4
  %i3 = add i32 %base, 3
  %o3 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i3
  store i32 %uv, ptr addrspace(1) %o3, align 4
  %i4 = add i32 %base, 4
  %o4 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i4
  store i32 %pv, ptr addrspace(1) %o4, align 4
  %i5 = add i32 %base, 5
  %r5 = zext i1 %pn to i32
  %o5 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i5
  store i32 %r5, ptr addrspace(1) %o5, align 4
";

/// Null constants are the null root, with the rule for its dereference (which Metal leaves
/// undefined): a pointer that can only be null loads 0 and drops its stores, and one whose other
/// candidate is a single slot dereferences that slot at the null pointer's offset (contained
/// there). `b1[i] = 100 + i`; thread `t` reads `b1[t]` through a `select` with null (`b1[0]` for
/// `t >= 4`, where the pointer compares equal to null), 0 through a GEP on null and through
/// constant-space null pointers, `b1[t]` or `b1[0]` through a `select` with `undef`, and `b1[t +
/// 8]` or `b1[0]` through a phi with a null incoming value; it stores through a `select` with
/// `poison`: `t` at `b2[t + 16]` for `t >= 4`, else 9 at `b2[0]`. Its store through null reaches no
/// buffer.
#[test]
fn null_constants_are_the_null_root() {
    const N: u32 = 8;
    let Some(bc) = assemble("nulls", &kernel("nulls", 3, NULL_BODY, "")) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "nulls", &p, &what);
        assert_eq!(uses(&plan, "access.pointer.compare_addresses"), 2, "{what}");
        let b1: Vec<u32> = (0..32).map(|i| 100 + i).collect();
        let slots = vec![vec![0xEE; 32 * N as usize], le_words(&b1), vec![0; 128]];
        let res = resources(&plan, &slots, N, &|i| slot_guest(i as u64));
        for out in run_orders(&m, &res, &what) {
            let w = words(&out[0]);
            for t in 0..N {
                let lo = t < 4;
                let odd = t % 2 == 1;
                let want = [
                    if lo { 100 + t } else { 100 },
                    u32::from(!lo),
                    0,
                    if lo { 100 } else { 100 + t },
                    if odd { 108 + t } else { 100 },
                    u32::from(!odd),
                ];
                let at = 8 * t as usize;
                assert_eq!(&w[at..at + 6], &want, "{what}: thread {t}");
            }
            assert_eq!(out[1], le_words(&b1), "{what}: b1");
            let got = words(&out[2]);
            for (i, x) in got.iter().enumerate() {
                let i = i as u32;
                let want = match i {
                    0 => 9,
                    20..24 => i - 16,
                    _ => 0,
                };
                assert_eq!(*x, want, "{what}: b2[{i}]");
            }
        }
    }
}

/// A loaded (wide) pointer merges with null constants: `p = b0[0]` (`b2`'s guest address); thread
/// `t` reads `b2[t]` through `select(t < 4, p + t, null)` and `b2[t + 8]` through a phi with a null
/// incoming value, and compares the loaded pointer with the static parameter `b2` (which it
/// points into) by address. Each merged pointer is dereferenced only on the lanes where it is not
/// null, which store 0 instead: a null dereference is undefined in Metal, and a wide pointer is
/// the address it holds, so its null would read address 0.
#[test]
fn wide_pointers_merge_with_null_and_compare_with_parameters() {
    const N: u32 = 8;
    let body = "  %p = load ptr addrspace(1), ptr addrspace(1) %b0, align 8
  %lo = icmp ult i32 %t, 4
  %pt = getelementptr inbounds i32, ptr addrspace(1) %p, i32 %t
  %s = select i1 %lo, ptr addrspace(1) %pt, ptr addrspace(1) null
  %eq = icmp eq ptr addrspace(1) %pt, %b2
  %lt = icmp ult ptr addrspace(1) %b2, %pt
  %odd = trunc i32 %t to i1
  br i1 %odd, label %a, label %m
a:
  %t8 = add i32 %t, 8
  %qa = getelementptr inbounds i32, ptr addrspace(1) %p, i32 %t8
  br label %m
m:
  %ph = phi ptr addrspace(1) [ %qa, %a ], [ null, %entry ]
  br i1 %lo, label %s_load, label %s_done
s_load:
  %sl = load i32, ptr addrspace(1) %s, align 4
  br label %s_done
s_done:
  %sv = phi i32 [ %sl, %s_load ], [ 0, %m ]
  br i1 %odd, label %p_load, label %p_done
p_load:
  %pl = load i32, ptr addrspace(1) %ph, align 4
  br label %p_done
p_done:
  %pv = phi i32 [ %pl, %p_load ], [ 0, %s_done ]
  %base = shl i32 %t, 2
  %o0 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %base
  store i32 %sv, ptr addrspace(1) %o0, align 4
  %i1 = add i32 %base, 1
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %i1
  store i32 %pv, ptr addrspace(1) %o1, align 4
  %i2 = add i32 %base, 2
  %r2 = zext i1 %eq to i32
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %i2
  store i32 %r2, ptr addrspace(1) %o2, align 4
  %i3 = add i32 %base, 3
  %r3 = zext i1 %lt to i32
  %o3 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %i3
  store i32 %r3, ptr addrspace(1) %o3, align 4
";
    let Some(bc) = assemble("wide_nulls", &kernel("wide_nulls", 3, body, "")) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "wide_nulls", &p, &what);
        assert_eq!(uses(&plan, "access.pointer.compare_addresses"), 2, "{what}");
        let b2: Vec<u32> = (0..32).map(|i| 200 + i).collect();
        let slots = vec![
            slot_guest(2).to_le_bytes().to_vec(),
            vec![0xEE; 16 * N as usize],
            le_words(&b2),
        ];
        let res = resources(&plan, &slots, N, &|i| slot_guest(i as u64));
        for out in run_orders(&m, &res, &what) {
            let w = words(&out[1]);
            for t in 0..N {
                let want = [
                    if t < 4 { 200 + t } else { 0 },
                    if t % 2 == 1 { 208 + t } else { 0 },
                    u32::from(t == 0),
                    u32::from(t > 0),
                ];
                let at = 4 * t as usize;
                assert_eq!(&w[at..at + 4], &want, "{what}: thread {t}");
            }
        }
    }
}

/// The table `@tab` of sixteen floats: element `i` is `1.5 i + 0.25`.
fn float_table() -> (String, Vec<f32>) {
    let values: Vec<f32> = (0..16u8).map(|i| f32::from(i) * 1.5 + 0.25).collect();
    let text: Vec<String> = values.iter().map(|v| format!("float {v:?}")).collect();
    let decl = format!(
        "@tab = internal addrspace(2) constant [16 x float] [{}], align 4\n",
        text.join(", ")
    );
    (decl, values)
}

/// The bytes of `values`.
fn le_floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The floats of `bytes`.
fn floats(bytes: &[u8]) -> Vec<f32> {
    words(bytes).into_iter().map(f32::from_bits).collect()
}

/// Thread `t` takes the `constant` parameter `b1` where it is odd and the table where it is even,
/// in branches that also store, so no `select` stands for them: the table once at an address its
/// arm computes (`&tab[t / 2]`) and once at a constant one (`&tab[2]`). It reads the first pointer
/// at 1 and the second at `t`.
#[test]
fn a_table_or_a_parameter_chosen_in_branches_reads_the_one_chosen() {
    const N: u32 = 8;
    let (decl, tab) = float_table();
    let body = "  %odd = trunc i32 %t to i1
  %o = getelementptr inbounds i32, ptr addrspace(1) %b2, i32 %t
  br i1 %odd, label %a, label %b
a:
  store i32 1, ptr addrspace(1) %o, align 4
  br label %m
b:
  store i32 2, ptr addrspace(1) %o, align 4
  %half = lshr i32 %t, 1
  %c = getelementptr inbounds [16 x float], ptr addrspace(2) @tab, i32 0, i32 %half
  br label %m
m:
  %p = phi ptr addrspace(2) [ %b1, %a ], [ %c, %b ]
  %q = phi ptr addrspace(2) [ %b1, %a ], [ getelementptr inbounds ([16 x float], ptr addrspace(2) @tab, i32 0, i32 2), %b ]
  %p1 = getelementptr inbounds float, ptr addrspace(2) %p, i32 1
  %x = load float, ptr addrspace(2) %p1, align 4
  %qt = getelementptr inbounds float, ptr addrspace(2) %q, i32 %t
  %y = load float, ptr addrspace(2) %qt, align 4
  %i0 = shl i32 %t, 1
  %o0 = getelementptr inbounds float, ptr addrspace(1) %b0, i32 %i0
  store float %x, ptr addrspace(1) %o0, align 4
  %i1 = or i32 %i0, 1
  %o1 = getelementptr inbounds float, ptr addrspace(1) %b0, i32 %i1
  store float %y, ptr addrspace(1) %o1, align 4
";
    let text = kernel("either", 3, body, &decl)
        .replace(
            "ptr addrspace(1) noundef \"air-buffer-no-alias\" %b1",
            "ptr addrspace(2) noundef \"air-buffer-no-alias\" %b1",
        )
        .replace(
            "i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1,",
            "i32 1, i32 1, !\"air.read\", !\"air.address_space\", i32 2,",
        );
    let Some(bc) = assemble("either", &text) else {
        return;
    };
    let given: Vec<f32> = (0..16u8).map(|i| 100.0 + f32::from(i)).collect();
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "either", &p, &what);
        let slots = vec![
            vec![0xEE; 8 * N as usize],
            le_floats(&given),
            vec![0; 4 * N as usize],
        ];
        let res = resources(&plan, &slots, N, &|i| slot_guest(i as u64));
        for out in run_orders(&m, &res, &what) {
            let got = floats(&out[0]);
            for t in 0..N as usize {
                let want = match t % 2 {
                    1 => [given[1], given[t]],
                    _ => [tab[t / 2 + 1], tab[2 + t]],
                };
                assert_eq!(&got[2 * t..2 * t + 2], &want, "{what}: thread {t}");
            }
        }
    }
}

/// `p = b0[0]`, a loaded pointer: the address of `b2`, or null. Thread `t` reads the table where it
/// is null and `p` where it is not, through a `select` at `t` and through a phi of branches that
/// store, whose table side is `&tab[3]`, at 1; and the table itself at a constant index and at `t`.
/// The table is the pipeline's data, whose address the function is pushed.
#[test]
fn a_table_or_a_loaded_pointer_reads_the_one_chosen() {
    const N: u32 = 8;
    let (decl, tab) = float_table();
    let body = "  %p = load ptr addrspace(2), ptr addrspace(1) %b0, align 8
  %null = icmp eq ptr addrspace(2) %p, null
  %s = select i1 %null, ptr addrspace(2) @tab, ptr addrspace(2) %p
  %n = getelementptr inbounds i32, ptr addrspace(1) %b3, i32 %t
  br i1 %null, label %a, label %b
a:
  store i32 1, ptr addrspace(1) %n, align 4
  br label %m
b:
  store i32 2, ptr addrspace(1) %n, align 4
  br label %m
m:
  %q = phi ptr addrspace(2) [ getelementptr inbounds ([16 x float], ptr addrspace(2) @tab, i32 0, i32 3), %a ], [ %p, %b ]
  %st = getelementptr inbounds float, ptr addrspace(2) %s, i32 %t
  %w = load float, ptr addrspace(2) %st, align 4
  %q1 = getelementptr inbounds float, ptr addrspace(2) %q, i32 1
  %x = load float, ptr addrspace(2) %q1, align 4
  %y = load float, ptr addrspace(2) getelementptr inbounds ([16 x float], ptr addrspace(2) @tab, i32 0, i32 5), align 4
  %zt = getelementptr inbounds [16 x float], ptr addrspace(2) @tab, i32 0, i32 %t
  %z = load float, ptr addrspace(2) %zt, align 4
  %v0 = insertelement <4 x float> undef, float %w, i32 0
  %v1 = insertelement <4 x float> %v0, float %x, i32 1
  %v2 = insertelement <4 x float> %v1, float %y, i32 2
  %v3 = insertelement <4 x float> %v2, float %z, i32 3
  %o = getelementptr inbounds <4 x float>, ptr addrspace(1) %b1, i32 %t
  store <4 x float> %v3, ptr addrspace(1) %o, align 16
";
    let Some(bc) = assemble("loaded", &kernel("loaded", 4, body, &decl)) else {
        return;
    };
    let given: Vec<f32> = (0..16u8).map(|i| 100.0 + f32::from(i)).collect();
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "loaded", &p, &what);
        let pushed = plan.push.fields.iter();
        assert!(
            pushed
                .clone()
                .any(|f| f.field == PushField::ConstantDataAddress),
            "{what}: the table has an address"
        );
        for null in [false, true] {
            let address = if null { 0 } else { slot_guest(2) };
            let slots = vec![
                address.to_le_bytes().to_vec(),
                vec![0xEE; 16 * N as usize],
                le_floats(&given),
                vec![0; 4 * N as usize],
            ];
            let res = resources(&plan, &slots, N, &|i| slot_guest(i as u64));
            let res = with_constants(&plan, res);
            for out in run_orders(&m, &res, &what) {
                let got = floats(&out[1]);
                for t in 0..N as usize {
                    let (w, x) = match null {
                        true => (tab[t], tab[4]),
                        false => (given[t], given[1]),
                    };
                    let want = [w, x, tab[5], tab[t]];
                    assert_eq!(
                        &got[4 * t..4 * t + 4],
                        &want,
                        "{what}, null {null}: thread {t}"
                    );
                }
            }
        }
    }
}

/// As [`a_table_or_a_loaded_pointer_reads_the_one_chosen`], with the element before the one chosen
/// as the constant: `&tab[-1]` or a loaded `p`, both read at `t + 1`. The table is the first of the
/// pipeline's data, so its side starts 4 bytes under the data's address, not 4 GiB past it.
#[test]
fn a_table_s_place_before_its_start_or_a_loaded_pointer_reads_the_one_chosen() {
    const N: u32 = 8;
    let (decl, tab) = float_table();
    let body = "  %p = load ptr addrspace(2), ptr addrspace(1) %b0, align 8
  %null = icmp eq ptr addrspace(2) %p, null
  %s = select i1 %null, ptr addrspace(2) getelementptr (float, ptr addrspace(2) @tab, i32 -1), ptr addrspace(2) %p
  %i = add i32 %t, 1
  %si = getelementptr float, ptr addrspace(2) %s, i32 %i
  %x = load float, ptr addrspace(2) %si, align 4
  %o = getelementptr inbounds float, ptr addrspace(1) %b1, i32 %t
  store float %x, ptr addrspace(1) %o, align 4
";
    let Some(bc) = assemble("before", &kernel("before", 3, body, &decl)) else {
        return;
    };
    let given: Vec<f32> = (0..16u8).map(|i| 100.0 + f32::from(i)).collect();
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "before", &p, &what);
        for (address, want) in [(0, &tab[..8]), (slot_guest(2), &given[1..9])] {
            let slots = vec![
                address.to_le_bytes().to_vec(),
                vec![0xEE; 4 * N as usize],
                le_floats(&given),
            ];
            let res = resources(&plan, &slots, N, &|i| slot_guest(i as u64));
            let res = with_constants(&plan, res);
            for out in run_orders(&m, &res, &what) {
                assert_eq!(floats(&out[1]), want, "{what}, p {address:#x}");
            }
        }
    }
}

/// Pointers into one constant global compare by their offsets. Thread `t` sums `tab[t & 3 ..]` by
/// walking a pointer to the end of the table (the loop stops when the advanced pointer equals the
/// end pointer) and also stores whether its start is below the end.
#[test]
fn constant_global_pointers_compare_by_offset() {
    const N: u32 = 8;
    let globals = "@tab = internal addrspace(2) constant [4 x i32] [i32 1, i32 20, i32 300, i32 4000], align 4";
    let body = "  %s = and i32 %t, 3
  %start = getelementptr inbounds [4 x i32], ptr addrspace(2) @tab, i32 0, i32 %s
  %end = getelementptr inbounds [4 x i32], ptr addrspace(2) @tab, i32 0, i32 4
  %below = icmp ult ptr addrspace(2) %start, %end
  br label %loop
loop:
  %p = phi ptr addrspace(2) [ %start, %entry ], [ %p1, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %a1, %loop ]
  %v = load i32, ptr addrspace(2) %p, align 4
  %a1 = add i32 %acc, %v
  %p1 = getelementptr inbounds i32, ptr addrspace(2) %p, i32 1
  %done = icmp eq ptr addrspace(2) %p1, %end
  br i1 %done, label %exit, label %loop
exit:
  %base = shl i32 %t, 1
  %o0 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %base
  store i32 %a1, ptr addrspace(1) %o0, align 4
  %i1 = add i32 %base, 1
  %r1 = zext i1 %below to i32
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %i1
  store i32 %r1, ptr addrspace(1) %o1, align 4
";
    let Some(bc) = assemble("walk", &kernel("walk", 1, body, globals)) else {
        return;
    };
    let tab = [1u32, 20, 300, 4000];
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "walk", &p, &what);
        assert_eq!(uses(&plan, "access.pointer.compare_offsets"), 2, "{what}");
        let slots = vec![vec![0xEE; 8 * N as usize]];
        let res = resources(&plan, &slots, N, &|i| slot_guest(i as u64));
        for out in run_orders(&m, &res, &what) {
            let w = words(&out[0]);
            for t in 0..N as usize {
                let sum: u32 = tab[t & 3..].iter().sum();
                assert_eq!(&w[2 * t..2 * t + 2], &[sum, 1], "{what}: thread {t}");
            }
        }
    }
}

/// Conversions and stores of static pointers: `ptrtoint` of `b1 + 12` to `i64`, `i32`, and `i1`,
/// and `b1 + 12` and null stored as pointers.
const CONVERT_BODY: &str = "  %p = getelementptr inbounds i8, ptr addrspace(1) %b1, i64 12
  %g = ptrtoint ptr addrspace(1) %p to i64
  store i64 %g, ptr addrspace(1) %b0, align 8
  %g32 = ptrtoint ptr addrspace(1) %p to i32
  %o8 = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 8
  store i32 %g32, ptr addrspace(1) %o8, align 4
  %g1 = ptrtoint ptr addrspace(1) %p to i1
  %g1z = zext i1 %g1 to i32
  %o12 = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 12
  store i32 %g1z, ptr addrspace(1) %o12, align 4
  %o16 = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 16
  store ptr addrspace(1) %p, ptr addrspace(1) %o16, align 8
  %o24 = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 24
  store ptr addrspace(1) null, ptr addrspace(1) %o24, align 8
  %v = load i32, ptr addrspace(1) %p, align 4
  %o32 = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 32
  store i32 %v, ptr addrspace(1) %o32, align 4
";

/// A static pointer converts to, and is stored as, its Metal address `SlotGuestBase +
/// displacement` (the guest base `0x1_FFFF_FFF8` makes the displacement carry into the high word),
/// and every result is exact. With the pointer stores volatile, each stored address is stored
/// volatile into the slot, as its two words through a storage view and as one `u64` at a device
/// address, and nothing else is volatile.
#[test]
fn static_pointers_convert_to_their_metal_addresses() {
    let volatile = CONVERT_BODY.replace("  store ptr", "  store volatile ptr");
    assert_eq!(volatile.matches("store volatile ptr").count(), 2);
    for (form, body, want_volatile) in [
        ("plain", CONVERT_BODY, (vec![], vec![])),
        ("volatile", volatile.as_str(), (vec![], vec![(SB, 4)])),
    ] {
        let Some(bc) = assemble("convert", &kernel("convert", 2, body, "")) else {
            return;
        };
        check_convert(&bc, form, &want_volatile);
    }
}

fn check_convert(bc: &[u8], form: &str, want_volatile: &(ByClass, ByClass)) {
    let g1: u64 = 0x1_FFFF_FFF8;
    for (what, p) in profiles() {
        let what = format!("{what} {form}");
        let (plan, m) = checked(bc, "convert", &p, &what);
        // The pointers are stored through `b0`, a storage view where the device binds a kernel's
        // buffers and reached at its address elsewhere; the stores' names carry its reach.
        assert_eq!(uses(&plan, "access.pointer.ptrtoint"), 3, "{what}");
        // `b1 + 12` is stored in its static form; the null constant, on a device with device
        // addresses (every device the one form compiles for), is the dynamic family's.
        assert_eq!(uses(&plan, "access.pointer.store_pointer"), 1, "{what}");
        assert_eq!(uses(&plan, "access.dynamic.store_pointer"), 1, "{what}");
        // Each stored address is two words through `b0`'s storage view, and one `u64` at its
        // device address.
        let b0 = (plan.slots.iter().flatten())
            .find(|c| c.slot.index == 0)
            .expect("planned slot");
        let (class, per) = match b0.form {
            BufferForm::Psb => (StorageClass::PhysicalStorageBuffer, 1),
            _ => (SB, 2),
        };
        let want_volatile = (
            want_volatile.0.clone(),
            (want_volatile.1.iter())
                .map(|&(_, n)| (class, n / 2 * per))
                .collect(),
        );
        assert_eq!(volatiles(&m), want_volatile, "{what}");
        let b1: Vec<u32> = (0..8).map(|i| 50 + i).collect();
        let slots = vec![vec![0xEE; 40], le_words(&b1)];
        let guest = |i: usize| if i == 1 { g1 } else { slot_guest(i as u64) };
        let res = resources(&plan, &slots, 1, &guest);
        let a = guest(1) + 12;
        let mut want = a.to_le_bytes().to_vec();
        want.extend_from_slice(&(a as u32).to_le_bytes());
        want.extend_from_slice(&u32::from(a & 1 == 1).to_le_bytes());
        want.extend_from_slice(&a.to_le_bytes());
        want.extend_from_slice(&0u64.to_le_bytes());
        want.extend_from_slice(&53u32.to_le_bytes());
        want.extend_from_slice(&[0xEE; 4]);
        for out in run_orders(&m, &res, &what) {
            assert_eq!(out[0], want, "{what}");
        }
    }
}

/// Counts by storage class.
type ByClass = Vec<(StorageClass, u32)>;

const SB: StorageClass = StorageClass::StorageBuffer;

/// The volatile loads and stores of `m` by the storage class of their pointer.
fn volatiles(m: &TypedModule) -> (ByClass, ByClass) {
    let class = |ptr| match m.value(ptr).and_then(|d| m.types().get(d.ty)) {
        Ok(Type::Pointer { class, .. }) => *class,
        other => panic!("an access through {other:?}"),
    };
    let (mut loads, mut stores) = (BTreeMap::new(), BTreeMap::new());
    for n in m.blocks().iter().flat_map(|b| &b.insts) {
        match &n.inst {
            Inst::Load { ptr, access } if access.volatile => {
                *loads.entry(class(*ptr)).or_insert(0) += 1
            }
            Inst::Store { ptr, access, .. } if access.volatile => {
                *stores.entry(class(*ptr)).or_insert(0) += 1
            }
            _ => {}
        }
    }
    (loads.into_iter().collect(), stores.into_iter().collect())
}

/// The null root is a device or constant pointer's. A threadgroup or private pointer merged with
/// its `null` (the arena family's, which has no null offset) stays a typed refusal or lowers; it is
/// never an internal error.
#[test]
fn a_null_threadgroup_or_private_select_side_is_no_internal_error() {
    let tg = "@tg = internal addrspace(3) global [8 x i32] undef, align 4";
    let bodies = [
        (
            "tg_select",
            tg,
            "  %c = icmp ult i32 %t, 4
  %p = getelementptr inbounds [8 x i32], ptr addrspace(3) @tg, i32 0, i32 %t
  store i32 %t, ptr addrspace(3) %p, align 4
  %s = select i1 %c, ptr addrspace(3) %p, ptr addrspace(3) null
  %v = load i32, ptr addrspace(3) %s, align 4
  store i32 %v, ptr addrspace(1) %b0, align 4
",
        ),
        (
            "private_select",
            "",
            "  %a = alloca [8 x i32], align 4
  %c = icmp ult i32 %t, 4
  %i = and i32 %t, 7
  %p = getelementptr inbounds [8 x i32], ptr %a, i32 0, i32 %i
  store i32 %t, ptr %p, align 4
  %s = select i1 %c, ptr %p, ptr null
  %v = load i32, ptr %s, align 4
  store i32 %v, ptr addrspace(1) %b0, align 4
",
        ),
        (
            "private_bytes_select",
            "",
            "  %a = alloca [16 x i8], align 4
  %c = icmp ult i32 %t, 4
  %i = and i32 %t, 3
  %o = shl i32 %i, 2
  %p = getelementptr inbounds i8, ptr %a, i32 %o
  store i32 %t, ptr %p, align 4
  %q = getelementptr inbounds i8, ptr %a, i32 1
  store i8 3, ptr %q, align 1
  %s = select i1 %c, ptr %p, ptr null
  %v = load i32, ptr %s, align 4
  store i32 %v, ptr addrspace(1) %b0, align 4
",
        ),
    ];
    for (name, globals, body) in bodies {
        let Some(bc) = assemble(name, &kernel(name, 1, body, globals)) else {
            return;
        };
        for stem in ["moltenvk-m3", "lavapipe"] {
            match compile(&bc, name, &profile(stem)) {
                Ok(_) | Err(Error::Unsupported(_)) => {}
                Err(e) => panic!("{name} on {stem}: {e:?}"),
            }
        }
    }
}
