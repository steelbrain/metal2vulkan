//! Atomics and stored pointers through dynamic roots end to end.
//!
//! - Atomics through a wide (dynamic-root) pointer act on the allocation its root entry names:
//!   every operation kind is exact under 64 contending invocations in both scheduling orders
//!   (`air` and LLVM atomics, a compare-and-swap loop, a native or looped `f32` add, and `u64`
//!   atomics where the profile has them); an out-of-bounds one acts on the sink and yields 0,
//!   and one through root 0 is counted under isolation. `i8`/`i16` atomics act on their fields
//!   of the containing words, exact and contained the same way.
//! - Coherent loads and stores through a wide pointer select the Vulkan memory model and carry
//!   the coherent memory operands.
//! - Memory intrinsics through wide pointers are exact and contained, and a `memmove` between
//!   endpoints that may alias compares their Metal addresses.
//! - A `memmove` to and from the bytes before a slot's address, by a constant or a run-time
//!   displacement, keeps its overlap, within the slot and between two slots of one allocation.
//! - Pointers stored into buffers and threadgroup cells are guest addresses that resolve back;
//!   stored and loaded volatile, their words are volatile accesses.
//! - A `memmove` between slots of one allocation, into the bytes before a slot's address too, runs
//!   in the direction their Metal addresses give.
//! - A pointer loaded from or stored into a buffer of bytes bound at a multiple of 2 that is none
//!   of 4, beside a single-byte access of it, is read or written at its own bytes.
//! - A private struct zero-filled by `memset` before its pointers are stored stays a forwarding
//!   cell, and a pointer slot the fill covers reads null, directly and through a copy; a fill over
//!   part of a slot opens the cell.
//!
//! Every module passes L3 on the tested profiles and runs on the CPU interpreter. `llvm-as`
//! assembles the kernels; without it the tests skip visibly.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use super::engine_word_phases::{bounds_word, slot_word};

use crate::budget::SPIRV_WORDS;
use crate::device::profile::DeviceProfile;
use crate::device::requirements::VkFeature;
use crate::device::{Device, DeviceDescription};
use crate::library::FunctionConstantValues;
use crate::lower::select::{LowerInputs, Plan};
use crate::pipeline::compile::{compile_bitcode, EntryRef};
use crate::pipeline::interface::{BufferForm, PushLoc, Window};
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, SlotRef, Stage};
use crate::pipeline::testing::{
    compile, engine_dir, fixtures_dir, link_and_validate, llvm_assemble, meter, typed_module_with,
    AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Order, Resources};
use crate::spirv::ir::{AtomicOp, Inst, StorageClass, Type, TypedModule};

const HEADER: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\ntarget triple = \"air64_v28-apple-macosx26.0.0\"\n\n";

/// The zero range's address: 16 bytes of zeros that a checked access outside its slot reaches.
const ZERO: u64 = 0x7_0000_0000;

/// The Metal address of `[[buffer(i)]]`, its device address under the identity domains.
const fn slot_guest(i: u64) -> u64 {
    0x0000_0001_0000_0000 + i * 0x1_0000
}
/// The Metal (and device) address of the extra allocation `k`.
const fn alloc_guest(k: u64) -> u64 {
    0x0000_0003_0000_0000 + k * 0x1_0000
}

/// Committed profile `stem` without `features` (a device below the runtime's floor where the floor
/// states one).
fn profile_without(stem: &str, features: &[VkFeature]) -> DeviceProfile {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles")
        .join(format!("{stem}.json"));
    let text = std::fs::read_to_string(path).expect("profile");
    let mut desc = DeviceDescription::from_khronos_json(&text, None).expect("description");
    for f in features {
        desc.features.remove(f);
    }
    Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone()
}

/// Profile-A profiles, with and without `u64` buffer atomics and the native `f32` add.
fn profiles() -> Vec<(String, DeviceProfile)> {
    ["moltenvk-m3", "lavapipe", "amd-rdna2-apu-radv"]
        .into_iter()
        .map(|stem| (stem.to_owned(), profile_without(stem, &[])))
        .collect()
}

pub(super) fn assemble(name: &str, text: &str) -> Option<Vec<u8>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "m2v-pointer-memory-{}-{}-{name}",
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

/// Kernel metadata for `name`: `buffers` read-write `device` buffers of element type `uint`
/// (`air.arg_type_size` 4), then the thread's index in its threadgroup.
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

/// A kernel `name(b0, .., b{buffers-1}, t)` with `body` and the declarations `decls`.
pub(super) fn kernel(name: &str, buffers: u32, body: &str, decls: &str) -> String {
    let params: Vec<String> = (0..buffers)
        .map(|i| format!("ptr addrspace(1) noundef \"air-buffer-no-alias\" %b{i}"))
        .collect();
    format!(
        "define void @{name}({}, i32 %t) {{\nentry:\n{body}  ret void\n}}\n\n{decls}\n{}",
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

/// The binder stand-in's memory: the kernel's buffers (each bound at its start, at its Metal
/// address, which under the identity domains is its device address) and extra allocations.
struct Memory {
    slots: Vec<Vec<u8>>,
    allocs: Vec<Vec<u8>>,
}

/// `[[buffer(slot)]]` bound at byte `offset` of the extra allocation `alloc` instead of at the
/// start of its own buffer (whose bytes are then unused): its `SlotGuestBase` is the word of the
/// allocation's address plus the offset, and its `SlotBounds` that offset and the allocation's
/// length. Only a device-address (`BufferForm::Psb`) slot reads its bytes there.
#[derive(Clone, Copy)]
struct Bind {
    slot: usize,
    alloc: usize,
    offset: u64,
}

/// The buffers of one run, in the order the output lists them: the slots, the extra
/// allocations, and the zero range.
struct Layout {
    slots: usize,
}

impl Layout {
    fn slot(&self, i: usize) -> usize {
        i
    }
    fn alloc(&self, k: usize) -> usize {
        self.slots + k
    }
}

/// The resources of `plan` over `mem` for `threads` invocations in one threadgroup.
fn resources(plan: &Plan, mem: &Memory, threads: u32) -> (Resources, Layout) {
    resources_bound(plan, mem, threads, &[])
}

/// [`resources`] with the slots of `binds` bound inside extra allocations.
fn resources_bound(plan: &Plan, mem: &Memory, threads: u32, binds: &[Bind]) -> (Resources, Layout) {
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([threads, 1, 1]));
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            panic!("{:?} spilled to the ArgumentTable", f.field);
        };
        let at = offset as usize;
        let bound = |s: SlotRef| binds.iter().find(|b| b.slot == s.index as usize);
        let bytes = match f.field {
            // A descriptor view reads a bound slot from its own buffer, not the allocation.
            PushField::SlotBindOffset(s) if bound(s).is_some() => {
                panic!("bound slot {} is a descriptor view", s.index)
            }
            // Zero residuals (every other buffer is bound at its start) and a dispatch at the
            // origin.
            PushField::SlotBindOffset(_) | PushField::DispatchRegion => vec![0; f.size as usize],
            // The bound buffer's address plus its bind offset.
            PushField::SlotGuestBase(s) => {
                let guest = match bound(s) {
                    Some(b) => alloc_guest(b.alloc as u64) + b.offset,
                    None => slot_guest(u64::from(s.index)),
                };
                slot_word(guest).to_le_bytes().to_vec()
            }
            PushField::SlotBounds(s) => match bound(s) {
                Some(b) => bounds_word(mem.allocs[b.alloc].len(), b.offset).to_vec(),
                None => bounds_word(mem.slots[s.index as usize].len(), 0).to_vec(),
            },
            PushField::ZeroAddress => ZERO.to_le_bytes().to_vec(),
            other => panic!("unexpected push field {other:?}"),
        };
        push[at..at + bytes.len()].copy_from_slice(&bytes);
    }
    let mut buffers: Vec<Buffer> = (mem.slots.iter().enumerate())
        .map(|(i, b)| Buffer {
            slot: Some(kslot(i as u32)),
            address: Some(slot_guest(i as u64)),
            bytes: b.clone(),
        })
        .collect();
    for (k, b) in mem.allocs.iter().enumerate() {
        buffers.push(Buffer {
            slot: None,
            address: Some(alloc_guest(k as u64)),
            bytes: b.clone(),
        });
    }
    buffers.push(Buffer {
        slot: None,
        address: Some(ZERO),
        bytes: vec![0; 16],
    });
    (
        Resources {
            buffers,
            push,
            spec,
        },
        Layout {
            slots: mem.slots.len(),
        },
    )
}

/// Compile entry `entry` of `bc` for `p` under `inputs`, pass L3, and return the plan and the
/// typed module the interpreter runs.
fn checked(
    bc: &[u8],
    entry: &str,
    p: &DeviceProfile,
    inputs: &LowerInputs,
    what: &str,
) -> (Plan, TypedModule) {
    let a = compile_bitcode(
        bc,
        EntryRef::Name(entry),
        &FunctionConstantValues::defaults(),
        p,
        inputs,
        &mut meter(),
        SPIRV_WORDS,
    )
    .unwrap_or_else(|e| panic!("{what}: {e}"));
    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
    let (plan, m) = typed_module_with(bc, entry, p, inputs).expect("module");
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

/// The uses of the strategy named `name`, with or without its in-shader check (`name` and
/// `name.checked`), and where `name` names no reach, whatever memory it reaches (`.psb`,
/// `.psb_and_view`).
fn uses(plan: &Plan, name: &str) -> u32 {
    plan.census()
        .iter()
        .filter(|(k, _)| {
            let k = k.strip_suffix(".checked").unwrap_or(k);
            let reach = (k.strip_suffix(".psb_and_view"))
                .or_else(|| k.strip_suffix(".psb"))
                .unwrap_or(k);
            k == name || reach == name
        })
        .map(|(_, (n, _))| *n)
        .sum()
}

/// The plan's memory intrinsics (`access.mem*`) and their uses, each side named by what it
/// reaches (`.to_psb` for a destination by device address, `.from_psb` for such a source).
fn intrinsics(plan: &Plan) -> Vec<(String, u32)> {
    plan.census()
        .into_iter()
        .filter(|(name, _)| name.starts_with("access.mem"))
        .map(|(name, (uses, _))| (name, uses))
        .collect()
}

/// The reach qualifier of a memory intrinsic between two of a kernel's buffer arguments on `p`:
/// none through bound views, `.to_psb.from_psb` at device addresses.
fn reach(p: &DeviceProfile) -> &'static str {
    match p.binds_kernel_buffers() {
        true => "",
        false => ".to_psb.from_psb",
    }
}

/// `(name, uses)` pairs as [`intrinsics`] lists them.
fn named(pairs: &[(&str, u32)]) -> Vec<(String, u32)> {
    pairs.iter().map(|&(n, u)| (n.to_owned(), u)).collect()
}

fn f(x: f32) -> u32 {
    x.to_bits()
}

/// Every thread loads the pointer `b0[0]` (a guest address) and applies one atomic of each kind
/// to the words it points at; thread `t` also tries an atomic 4096·(t + 1) bytes past the
/// pointer (out of bounds) and one through the null pointer `b0[1]`. The old values are
/// stored to `b1`.
const WIDE_BODY: &str = "  %p = load ptr addrspace(1), ptr addrspace(1) %b0, align 8
  %o0 = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %p, i32 1, i32 0, i32 2, i1 true)
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %p, i64 1
  %o1 = call i32 @air.atomic.global.max.s.i32(ptr addrspace(1) %p1, i32 %t, i32 0, i32 2, i1 true)
  %p2 = getelementptr inbounds i32, ptr addrspace(1) %p, i64 2
  %t1 = add i32 %t, 1
  %cx = cmpxchg ptr addrspace(1) %p2, i32 0, i32 %t1 monotonic monotonic, align 4
  %p3 = getelementptr inbounds i32, ptr addrspace(1) %p, i64 3
  %f3 = call float @air.atomic.global.add.f32(ptr addrspace(1) %p3, float 5.000000e-01, i32 0, i32 2, i1 true)
  %p4 = getelementptr inbounds i32, ptr addrspace(1) %p, i64 4
  %o4 = atomicrmw nand ptr addrspace(1) %p4, i32 -1 monotonic, align 4
  %tf = uitofp i32 %t to float
  %p5 = getelementptr inbounds i32, ptr addrspace(1) %p, i64 5
  %f5 = call float @air.atomic.global.max.f32(ptr addrspace(1) %p5, float %tf, i32 0, i32 2, i1 true)
  %p6 = getelementptr inbounds i32, ptr addrspace(1) %p, i64 6
  store atomic i32 77, ptr addrspace(1) %p6 monotonic, align 4
  %p7 = getelementptr inbounds i32, ptr addrspace(1) %p, i64 7
  %l7 = load atomic i32, ptr addrspace(1) %p7 acquire, align 4
  %old = extractvalue { i32, i1 } %cx, 0
  %q0 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %t
  store i32 %o0, ptr addrspace(1) %q0, align 4
  %i1 = add i32 %t, 64
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %i1
  store i32 %old, ptr addrspace(1) %q1, align 4
  %i4 = add i32 %t, 256
  %q4 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %i4
  %b3 = bitcast float %f3 to i32
  store i32 %b3, ptr addrspace(1) %q4, align 4
  %i5 = add i32 %t, 320
  %q5 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %i5
  store i32 %l7, ptr addrspace(1) %q5, align 4
";

const WIDE_DECLS: &str =
    "declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)
declare i32 @air.atomic.global.max.s.i32(ptr addrspace(1), i32, i32, i32, i1)
declare float @air.atomic.global.add.f32(ptr addrspace(1), float, i32, i32, i1)
declare float @air.atomic.global.max.f32(ptr addrspace(1), float, i32, i32, i1)
";

/// Atomics through a loaded pointer are exact under contention. (Under the identity domains an
/// access through a loaded pointer is at its address, unchecked: no out-of-bounds one runs here.)
#[test]
fn atomics_through_a_loaded_pointer_are_exact() {
    const N: u32 = 64;
    let Some(bc) = assemble(
        "wide_atomics",
        &kernel("wide_atomics", 2, WIDE_BODY, WIDE_DECLS),
    ) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "wide_atomics", &p, &LowerInputs::new(), &what);
        // add and max.
        assert_eq!(uses(&plan, "access.atomic.wide.rmw"), 2, "{what}");
        assert_eq!(uses(&plan, "access.atomic.wide.cmpxchg"), 1, "{what}");
        assert_eq!(uses(&plan, "access.atomic.wide.cas"), 1, "{what}");
        assert_eq!(uses(&plan, "access.atomic.wide.float_cas"), 2, "{what}");
        let mut target = vec![0u32; 16];
        target[1] = (-5i32) as u32;
        target[5] = f(-1.0);
        target[7] = 0xABCD;
        let mut ptrs = vec![0u8; 16];
        ptrs[..8].copy_from_slice(&alloc_guest(0).to_le_bytes());
        let mem = Memory {
            slots: vec![ptrs, vec![0; 4 * 6 * N as usize]],
            allocs: vec![le_words(&target)],
        };
        let (res, at) = resources(&plan, &mem, N);
        for out in run_orders(&m, &res, &what) {
            let w = words(&out[at.alloc(0)]);
            assert_eq!(w[0], N, "{what}: add");
            assert_eq!(w[1], N - 1, "{what}: max.s");
            let o = words(&out[at.slot(1)]);
            let winners: Vec<u32> = (0..N).filter(|t| o[64 + *t as usize] == 0).collect();
            assert_eq!(winners.len(), 1, "{what}: one cmpxchg winner");
            assert_eq!(w[2], winners[0] + 1, "{what}: cmpxchg");
            assert_eq!(w[3], f(0.5 * N as f32), "{what}: float add");
            assert_eq!(w[4], 0, "{what}: nand toggled an even number of times");
            assert_eq!(w[5], f((N - 1) as f32), "{what}: float max");
            assert_eq!(w[6], 77, "{what}: store");
            assert_eq!(&w[8..], &[0; 8], "{what}: bytes past the objects");
            let mut olds: Vec<u32> = o[..N as usize].to_vec();
            olds.sort_unstable();
            assert_eq!(olds, (0..N).collect::<Vec<_>>(), "{what}: add olds");
            let mut fl: Vec<u32> = o[256..256 + N as usize].to_vec();
            fl.sort_unstable_by(|a, b| f32::from_bits(*a).total_cmp(&f32::from_bits(*b)));
            let want: Vec<u32> = (0..N).map(|k| f(0.5 * k as f32)).collect();
            assert_eq!(fl, want, "{what}: float add olds");
            assert!(o[320..384].iter().all(|x| *x == 0xABCD), "{what}: load");
        }
    }
}

/// Every thread applies `u64` atomics through the loaded pointer `b0[0]`.
const WIDE64_BODY: &str = "  %p = load ptr addrspace(1), ptr addrspace(1) %b0, align 8
  %tz = zext i32 %t to i64
  %big = shl i64 %tz, 40
  %o0 = atomicrmw add ptr addrspace(1) %p, i64 %big monotonic, align 8
  %p1 = getelementptr inbounds i64, ptr addrspace(1) %p, i64 1
  %o1 = call i64 @air.atomic.global.max.u.i64(ptr addrspace(1) %p1, i64 %big, i32 0, i32 2, i1 true)
  %p2 = getelementptr inbounds i64, ptr addrspace(1) %p, i64 2
  %t1 = add i64 %tz, 1
  %cx = cmpxchg ptr addrspace(1) %p2, i64 0, i64 %t1 monotonic monotonic, align 8
  %old = extractvalue { i64, i1 } %cx, 0
  %q = getelementptr inbounds i64, ptr addrspace(1) %b1, i32 %t
  store i64 %old, ptr addrspace(1) %q, align 8
";

/// `u64` atomics through a loaded pointer are exact where the profile has
/// `shaderBufferInt64Atomics`, and refused naming it elsewhere.
#[test]
fn int64_atomics_through_a_loaded_pointer_follow_the_profile() {
    const N: u32 = 64;
    let decls = "declare i64 @air.atomic.global.max.u.i64(ptr addrspace(1), i64, i32, i32, i1)\n";
    let Some(bc) = assemble("wide64", &kernel("wide64", 2, WIDE64_BODY, decls)) else {
        return;
    };
    for (what, p) in profiles() {
        if !p.fields().leaf.buffer_int64_atomics {
            let e = compile(&bc, "wide64", &p).expect_err("refused");
            let crate::error::Error::Unsupported(u) = e else {
                panic!("{what}: {e:?}");
            };
            assert_eq!(
                (u.feature, u.needs),
                (
                    crate::error::Feature::Int64Atomics,
                    crate::error::Needs::AnyOf(vec![vec![crate::error::Capability::Feature(
                        VkFeature::ShaderBufferInt64Atomics
                    )]])
                ),
                "{what}"
            );
            continue;
        }
        let (plan, m) = checked(&bc, "wide64", &p, &LowerInputs::new(), &what);
        let mut ptrs = vec![0u8; 8];
        ptrs.copy_from_slice(&alloc_guest(0).to_le_bytes());
        let mem = Memory {
            slots: vec![ptrs, vec![0; 8 * N as usize]],
            allocs: vec![vec![0; 32]],
        };
        let (res, at) = resources(&plan, &mem, N);
        for out in run_orders(&m, &res, &what) {
            let w: Vec<u64> = out[at.alloc(0)]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect();
            let sum: u64 = (0..u64::from(N)).map(|t| t << 40).sum();
            assert_eq!(w[0], sum, "{what}: add");
            assert_eq!(w[1], u64::from(N - 1) << 40, "{what}: max");
            let olds: Vec<u64> = out[at.slot(1)]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect();
            let winners: Vec<usize> = (0..N as usize).filter(|t| olds[*t] == 0).collect();
            assert_eq!(winners.len(), 1, "{what}: one winner");
            assert_eq!(w[2], winners[0] as u64 + 1, "{what}: cmpxchg");
        }
    }
}

/// Every thread applies `i8` and `i16` atomics through the loaded pointer `b0[0]`: a byte add
/// on field `t & 3` of word 0, a half-word compare-exchange and signed max in word 1, and a byte
/// load of word 2. The old values are stored to `b1`.
const NARROW_BODY: &str = "  %p = load ptr addrspace(1), ptr addrspace(1) %b0, align 8
  %k = and i32 %t, 3
  %kz = zext i32 %k to i64
  %pb = getelementptr inbounds i8, ptr addrspace(1) %p, i64 %kz
  %o0 = atomicrmw add ptr addrspace(1) %pb, i8 1 monotonic, align 1
  %t16 = trunc i32 %t to i16
  %t1 = add i16 %t16, 1
  %ph = getelementptr inbounds i16, ptr addrspace(1) %p, i64 2
  %cx = cmpxchg ptr addrspace(1) %ph, i16 0, i16 %t1 monotonic monotonic, align 2
  %ts = sub i16 %t16, 100
  %pm = getelementptr inbounds i16, ptr addrspace(1) %p, i64 3
  %o2 = atomicrmw max ptr addrspace(1) %pm, i16 %ts monotonic, align 2
  %pl = getelementptr inbounds i8, ptr addrspace(1) %p, i64 8
  %l = load atomic i8, ptr addrspace(1) %pl acquire, align 1
  %old = extractvalue { i16, i1 } %cx, 0
  %w0 = zext i8 %o0 to i32
  %q0 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %t
  store i32 %w0, ptr addrspace(1) %q0, align 4
  %w1 = zext i16 %old to i32
  %i1 = add i32 %t, 64
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %i1
  store i32 %w1, ptr addrspace(1) %q1, align 4
  %w4 = zext i8 %l to i32
  %i4 = add i32 %t, 256
  %q4 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %i4
  store i32 %w4, ptr addrspace(1) %q4, align 4
";

/// Narrow atomics through a loaded pointer operate on the fields of their containing words at the
/// pointer's device address, exact under contention. (Under the identity domains an access
/// through a loaded pointer is at its address, unchecked: no out-of-bounds one runs here.)
#[test]
fn narrow_atomics_through_a_loaded_pointer_are_exact() {
    const N: u32 = 64;
    let Some(bc) = assemble("wide_narrow", &kernel("wide_narrow", 2, NARROW_BODY, "")) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "wide_narrow", &p, &LowerInputs::new(), &what);
        // The load; the add, cmpxchg and max.
        assert_eq!(uses(&plan, "access.atomic.wide.narrow"), 1, "{what}");
        assert_eq!(uses(&plan, "access.atomic.wide.narrow_cas"), 3, "{what}");
        let mut target = vec![0u32; 4];
        target[1] = 0x8000_0000;
        target[2] = 0x0000_00AB;
        let mut ptrs = vec![0u8; 16];
        ptrs[..8].copy_from_slice(&alloc_guest(0).to_le_bytes());
        let mem = Memory {
            slots: vec![ptrs, vec![0; 4 * 5 * N as usize]],
            allocs: vec![le_words(&target)],
        };
        let (res, at) = resources(&plan, &mem, N);
        for out in run_orders(&m, &res, &what) {
            let w = words(&out[at.alloc(0)]);
            assert_eq!(w[0], 0x1010_1010, "{what}: byte adds");
            let o = words(&out[at.slot(1)]);
            let winners: Vec<u32> = (0..N).filter(|t| o[64 + *t as usize] == 0).collect();
            assert_eq!(winners.len(), 1, "{what}: one cmpxchg winner");
            // max(-32768, t - 100) over t < 64 is -37 (0xFFDB).
            assert_eq!(
                w[1],
                0xFFDB_0000 | (winners[0] + 1),
                "{what}: cmpxchg and max"
            );
            assert_eq!(
                &w[2..],
                &[0xAB, 0],
                "{what}: the load and the bytes past the fields"
            );
            for k in 0..4 {
                let mut olds: Vec<u32> = (0..N as usize)
                    .filter(|t| t % 4 == k)
                    .map(|t| o[t])
                    .collect();
                olds.sort_unstable();
                assert_eq!(olds, (0..N / 4).collect::<Vec<_>>(), "{what}: field {k}");
            }
            assert!(o[256..320].iter().all(|x| *x == 0xAB), "{what}: load");
        }
    }
}

/// Every thread stores the byte `t ^ 0xA5` at byte `t` and the half `(257t) ^ 0xA5A5` at byte
/// `64 + 2t` of the loaded pointer `b0[0]`'s allocation, loads the byte at `192 + t` and the half
/// at `256 + 2t` into `b1[t]` and `b1[64 + t]`.
const NARROW_STORE_BODY: &str = "  %p = load ptr addrspace(1), ptr addrspace(1) %b0, align 8
  %tz = zext i32 %t to i64
  %t8 = trunc i32 %t to i8
  %x8 = xor i8 %t8, -91
  %pb = getelementptr inbounds i8, ptr addrspace(1) %p, i64 %tz
  store i8 %x8, ptr addrspace(1) %pb, align 1
  %t16 = trunc i32 %t to i16
  %m16 = mul i16 %t16, 257
  %x16 = xor i16 %m16, -23131
  %ih = add i64 %tz, 32
  %ph = getelementptr inbounds i16, ptr addrspace(1) %p, i64 %ih
  store i16 %x16, ptr addrspace(1) %ph, align 2
  %ilb = add i64 %tz, 192
  %plb = getelementptr inbounds i8, ptr addrspace(1) %p, i64 %ilb
  %lb = load i8, ptr addrspace(1) %plb, align 1
  %ilh = add i64 %tz, 128
  %plh = getelementptr inbounds i16, ptr addrspace(1) %p, i64 %ilh
  %lh = load i16, ptr addrspace(1) %plh, align 2
  %q0 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %t
  %lb32 = zext i8 %lb to i32
  store i32 %lb32, ptr addrspace(1) %q0, align 4
  %i1 = add i32 %t, 64
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %i1
  %lh32 = zext i16 %lh to i32
  store i32 %lh32, ptr addrspace(1) %q1, align 4
";

/// The loads and stores of `m` through `PhysicalStorageBuffer` pointers to 8- and 16-bit
/// integers, as `[8-bit loads, 8-bit stores, 16-bit loads, 16-bit stores]`, and its word `and`
/// atomics: the first of a sub-word store's pair.
fn narrow_psb_accesses(m: &TypedModule) -> ([u32; 4], u32) {
    let width = |ptr| match m.value(ptr).and_then(|d| m.types().get(d.ty)) {
        Ok(Type::Pointer {
            class: StorageClass::PhysicalStorageBuffer,
            pointee,
        }) => match m.types().get(*pointee) {
            Ok(Type::Int { width, .. }) if *width < 32 => Some(*width),
            _ => None,
        },
        _ => None,
    };
    let (mut counts, mut pair) = ([0u32; 4], 0);
    for n in m.blocks().iter().flat_map(|b| &b.insts) {
        match &n.inst {
            Inst::Load { ptr, .. } => match width(*ptr) {
                Some(8) => counts[0] += 1,
                Some(16) => counts[2] += 1,
                _ => {}
            },
            Inst::Store { ptr, .. } => match width(*ptr) {
                Some(8) => counts[1] += 1,
                Some(16) => counts[3] += 1,
                _ => {}
            },
            Inst::Atomic {
                op: AtomicOp::And, ..
            } => pair += 1,
            _ => {}
        }
    }
    (counts, pair)
}

/// An 8- and a 16-bit store through a loaded (device-address) pointer is one narrow `OpStore`
/// where the profile has the width's storage access (`storageBuffer8BitAccess`,
/// `storageBuffer16BitAccess`), without the sub-word store's `and`/`or` word atomics, and its
/// narrow loads are one narrow `OpLoad`; without the access both stay word accesses, the stores
/// the atomic pair. Either way the stores and loads are exact and the neighbouring bytes kept.
#[test]
fn narrow_stores_through_a_loaded_pointer_are_native_where_the_profile_has_the_access() {
    const N: u32 = 64;
    let Some(bc) = assemble(
        "wide_narrow_store",
        &kernel("wide_narrow_store", 2, NARROW_STORE_BODY, ""),
    ) else {
        return;
    };
    let both = [
        VkFeature::StorageBuffer8BitAccess,
        VkFeature::StorageBuffer16BitAccess,
    ];
    let mut cases: Vec<(String, DeviceProfile)> = profiles();
    for stem in ["moltenvk-m3", "lavapipe"] {
        for removed in [&both[..1], &both[1..], &both[..]] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../metal2vulkan-validation/profiles")
                .join(format!("{stem}.json"));
            let text = std::fs::read_to_string(path).expect("profile");
            let mut desc = DeviceDescription::from_khronos_json(&text, None).expect("description");
            for f in removed {
                desc.features.remove(f);
            }
            let p = Device::from_queries(desc)
                .expect("device")
                .profile()
                .clone();
            cases.push((format!("{stem} -{removed:?}"), p));
        }
    }
    let (mut native, mut paired) = (0, 0);
    for (what, p) in cases {
        let (plan, m) = checked(&bc, "wide_narrow_store", &p, &LowerInputs::new(), &what);
        let has = crate::memory::leaf::Units::storage_on(&p);
        let (counts, pair) = narrow_psb_accesses(&m);
        let (b, h) = (u32::from(has.u8), u32::from(has.u16));
        // One byte load and store; one half load and store.
        assert_eq!(
            counts,
            [b, b, h, h],
            "{what}: narrow device-address loads and stores"
        );
        // The store of a width without the access is the atomic pair.
        assert_eq!(
            pair,
            (1 - b) + (1 - h),
            "{what}: the sub-word store's atomics"
        );
        if has.u8 && has.u16 {
            native += 1;
        }
        if !has.u8 && !has.u16 {
            paired += 1;
        }
        let pattern: Vec<u8> = (0..384u32).map(|i| (i * 7 + 3) as u8).collect();
        let mut ptrs = vec![0u8; 16];
        ptrs[..8].copy_from_slice(&alloc_guest(0).to_le_bytes());
        let mem = Memory {
            slots: vec![ptrs, vec![0; 4 * 3 * N as usize]],
            allocs: vec![pattern.clone()],
        };
        let (res, at) = resources(&plan, &mem, N);
        let mut want = pattern.clone();
        for t in 0..N as usize {
            want[t] = t as u8 ^ 0xA5;
            let h = ((257 * t) as u16 ^ 0xA5A5).to_le_bytes();
            want[64 + 2 * t..66 + 2 * t].copy_from_slice(&h);
        }
        for out in run_orders(&m, &res, &what) {
            assert_eq!(out[at.alloc(0)], want, "{what}: the allocation");
            let o = words(&out[at.slot(1)]);
            for t in 0..N as usize {
                assert_eq!(o[t], u32::from(pattern[192 + t]), "{what}: byte load {t}");
                let h = u16::from_le_bytes([pattern[256 + 2 * t], pattern[257 + 2 * t]]);
                assert_eq!(o[64 + t], u32::from(h), "{what}: half load {t}");
            }
        }
    }
    assert!(native > 0 && paired > 0, "both forms ran");
}

/// Every thread stores `3t` coherently to word `t` of the loaded pointer `b0[0]`'s allocation,
/// meets the others at a device barrier, and loads its neighbour's word coherently into `b1`.
const COHERENT_BODY: &str = "  %p = load ptr addrspace(1), ptr addrspace(1) %b0, align 8
  %pt = getelementptr inbounds i32, ptr addrspace(1) %p, i32 %t
  %t3 = mul i32 %t, 3
  call void @air.store.device_coherent.i32.p1i32(i32 %t3, ptr addrspace(1) %pt)
  call void @air.wg.barrier(i32 1, i32 1)
  %n = add i32 %t, 1
  %m = and i32 %n, 63
  %pm = getelementptr inbounds i32, ptr addrspace(1) %p, i32 %m
  %v = call i32 @air.load.system_coherent.volatile.i32.p1i32(ptr addrspace(1) %pm)
  %q = getelementptr inbounds i32, ptr addrspace(1) %b1, i32 %t
  store i32 %v, ptr addrspace(1) %q, align 4
";

const COHERENT_DECLS: &str = "declare void @air.wg.barrier(i32, i32)
declare void @air.store.device_coherent.i32.p1i32(i32, ptr addrspace(1))
declare i32 @air.load.system_coherent.volatile.i32.p1i32(ptr addrspace(1))
";

/// Coherent accesses through a loaded pointer carry `MakePointerAvailable` (stores) and
/// `MakePointerVisible` (loads) under the Vulkan memory model where the profile has it, and the
/// neighbour exchange is exact; elsewhere they refuse naming `vulkanMemoryModel`.
#[test]
fn coherent_accesses_through_a_loaded_pointer_are_exact() {
    use crate::error::{Capability, Error, Feature, Unsupported};
    use crate::spirv::ir::Inst;
    const N: usize = 64;
    let Some(bc) = assemble(
        "wide_coherent",
        &kernel("wide_coherent", 2, COHERENT_BODY, COHERENT_DECLS),
    ) else {
        return;
    };
    for (what, p) in profiles() {
        if !p.fields().vulkan_memory_model {
            let e = compile(&bc, "wide_coherent", &p).expect_err("refused");
            let want = Unsupported::needs(
                Feature::CoherentMemory,
                Capability::Feature(VkFeature::VulkanMemoryModel),
            );
            let Error::Unsupported(u) = e else {
                panic!("{what}: {e:?}");
            };
            assert_eq!((u.feature, u.needs), (want.feature, want.needs), "{what}");
            continue;
        }
        let (plan, m) = checked(&bc, "wide_coherent", &p, &LowerInputs::new(), &what);
        assert_eq!(uses(&plan, "access.dynamic.store"), 1, "{what}");
        assert_eq!(uses(&plan, "access.dynamic.load"), 1, "{what}");
        let (mut available, mut visible) = (0, 0);
        for b in m.blocks() {
            for n in &b.insts {
                match &n.inst {
                    Inst::Store { access, .. } if access.make_available.is_some() => {
                        assert!(access.non_private, "{what}");
                        available += 1;
                    }
                    Inst::Load { access, .. } if access.make_visible.is_some() => {
                        assert!(access.non_private && access.volatile, "{what}");
                        visible += 1;
                    }
                    _ => {}
                }
            }
        }
        assert!(available >= 1 && visible >= 1, "{what}");
        let mut ptrs = vec![0u8; 8];
        ptrs.copy_from_slice(&alloc_guest(0).to_le_bytes());
        let mem = Memory {
            slots: vec![ptrs, vec![0; 4 * N]],
            allocs: vec![vec![0; 4 * N]],
        };
        let (res, at) = resources(&plan, &mem, N as u32);
        for out in run_orders(&m, &res, &what) {
            let w = words(&out[at.alloc(0)]);
            let o = words(&out[at.slot(1)]);
            for t in 0..N {
                assert_eq!(w[t], 3 * t as u32, "{what}: coherent store {t}");
                assert_eq!(o[t], 3 * ((t + 1) % N) as u32, "{what}: coherent load {t}");
            }
        }
    }
}

/// The public fixture `kernel_device_address_field_atomic`, without its `llvm.lifetime` markers:
/// both buffer pointers are parked in a private struct, and the (inlined) helper reads one back
/// and runs an integer compare-exchange on a float slot through it, returning `expected`.
const FIELD_ATOMIC: &str = "%struct.cache = type { ptr addrspace(1), ptr addrspace(1) }

define void @field_atomic(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, ptr addrspace(1) noundef \"air-buffer-no-alias\" %2, i32 noundef %3) {
  %5 = alloca %struct.cache, align 8
  %7 = getelementptr inbounds %struct.cache, ptr %5, i64 0, i32 0
  store ptr addrspace(1) %0, ptr %7, align 8
  %8 = getelementptr inbounds %struct.cache, ptr %5, i64 0, i32 1
  store ptr addrspace(1) %1, ptr %8, align 8
  %9 = call fastcc i32 @claim(ptr noundef nonnull align 8 dereferenceable(16) %5, i32 noundef %3)
  %10 = zext i32 %3 to i64
  %11 = getelementptr inbounds i32, ptr addrspace(1) %2, i64 %10
  store i32 %9, ptr addrspace(1) %11, align 4
  ret void
}

define internal fastcc i32 @claim(ptr noundef nonnull readonly align 8 dereferenceable(16) %0, i32 noundef %1) {
  %3 = alloca i32, align 4
  %4 = getelementptr inbounds %struct.cache, ptr %0, i64 0, i32 0
  %5 = load ptr addrspace(1), ptr %4, align 8
  %6 = zext i32 %1 to i64
  %7 = getelementptr inbounds float, ptr addrspace(1) %5, i64 %6
  %8 = add i32 %1, 100
  store i32 0, ptr %3, align 4
  %11 = call i32 @air.atomic.global.cmpxchg.weak.i32(ptr addrspace(1) %7, ptr nonnull %3, i32 %8, i32 0, i32 0, i32 2, i1 true)
  %12 = load i32, ptr %3, align 4
  ret i32 %12
}

declare i32 @air.atomic.global.cmpxchg.weak.i32(ptr addrspace(1), ptr, i32, i32, i32, i32, i1)

!air.kernel = !{!9}
!air.version = !{!20}
!air.language_version = !{!21}
!9 = !{ptr @field_atomic, !10, !11}
!10 = !{}
!11 = !{!12, !13, !14, !15}
!12 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"slots\"}
!13 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"aux\"}
!14 = !{i32 2, !\"air.buffer\", !\"air.location_index\", i32 2, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}
!15 = !{i32 3, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"gid\"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!\"Metal\", i32 4, i32 0, i32 0}
";

/// Run `field_atomic` (or its open-cell variant) compiled as `plan`/`m` over 32 threads: the
/// compare-exchange through the pointer read back succeeds on the even threads' zero slots
/// (writing `i + 100`) and fails on the odd threads' 3.5 slots, `expected` holding the value
/// observed either way (the fixture's documented result), and no resident-set search misses.
fn check_field_atomic(plan: &Plan, m: &TypedModule, what: &str) {
    const N: u32 = 32;
    let slots: Vec<u32> = (0..N)
        .map(|i| if i % 2 == 0 { 0 } else { f(3.5) })
        .collect();
    let mem = Memory {
        slots: vec![le_words(&slots), vec![0; 16], vec![0; 4 * N as usize]],
        allocs: Vec::new(),
    };
    let (res, at) = resources(plan, &mem, N);
    for out in run_orders(m, &res, what) {
        let s = words(&out[at.slot(0)]);
        let o = words(&out[at.slot(2)]);
        for i in 0..N as usize {
            if i % 2 == 0 {
                assert_eq!((s[i], o[i]), (i as u32 + 100, 0), "{what}: thread {i}");
            } else {
                assert_eq!((s[i], o[i]), (f(3.5), f(3.5)), "{what}: thread {i}");
            }
        }
        assert_eq!(words(&out[at.slot(1)]), vec![0; 4], "{what}: aux untouched");
    }
}

/// A pointer parked in a private struct whose field one store writes, ahead of the read, is read
/// back as that pointer itself (`canon::forward`): no cell is left, and the compare-exchange
/// through it is exact (`slots`). The other field, which nothing reads back, goes with the struct.
/// (The copied and zero-filled variants below keep the struct a forwarding cell.)
#[test]
fn a_pointer_parked_in_a_private_struct_is_exact() {
    let Some(bc) = assemble("field_atomic", FIELD_ATOMIC) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "field_atomic", &p, &LowerInputs::new(), &what);
        assert_eq!(uses(&plan, "access.cell.store"), 0, "{what}");
        assert_eq!(uses(&plan, "access.cell.load"), 0, "{what}");
        assert_eq!(uses(&plan, "access.atomic.buffer.cmpxchg"), 1, "{what}");
        check_field_atomic(&plan, &m, &what);
    }
}

/// `FIELD_ATOMIC` with the struct copied whole by `memcpy` into `%copy` before the helper reads
/// the copy, plus `extra` after the copy.
fn field_atomic_copied(extra: &str) -> String {
    let text = FIELD_ATOMIC
        .replace(
            "  %5 = alloca %struct.cache, align 8\n",
            "  %5 = alloca %struct.cache, align 8\n  %copy = alloca %struct.cache, align 8\n",
        )
        .replace(
            "  %9 = call fastcc i32 @claim(ptr noundef nonnull align 8 dereferenceable(16) %5,",
            &format!(
                "  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %copy, ptr align 8 %5, i64 16, i1 false)\n{extra}  \
                 %9 = call fastcc i32 @claim(ptr noundef nonnull align 8 dereferenceable(16) %copy,"
            ),
        )
        .replace(
            "declare i32 @air.atomic.global.cmpxchg.weak.i32(",
            "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\ndeclare i32 @air.atomic.global.cmpxchg.weak.i32(",
        );
    assert!(text.contains("%copy,") && text.contains("@llvm.memcpy"));
    text
}

/// The same struct copied whole by `memcpy` before the helper reads it: the copy moves both pointer
/// slots, so both allocas stay forwarding cells, and the pointer read back from the copy is exactly
/// the one stored into the original, a static fat pointer.
#[test]
fn a_pointer_copied_through_a_private_struct_is_exact() {
    let Some(bc) = assemble("field_atomic", &field_atomic_copied("")) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "field_atomic", &p, &LowerInputs::new(), &what);
        assert_eq!(uses(&plan, "access.cell.store"), 2, "{what}");
        assert_eq!(uses(&plan, "access.cell.load"), 1, "{what}");
        assert_eq!(uses(&plan, "access.atomic.buffer.cmpxchg"), 1, "{what}");
        check_field_atomic(&plan, &m, &what);
    }
}

/// The copy's second pointer slot is also read as data, so the copy is an open cell, and the copy
/// into it is a data access over the original's slots: both allocas are open cells. Each pointer is
/// stored as its guest address (`access.pointer.store_pointer.arena`), the one read back from the
/// copy is read at the address it holds, and the compare-exchange through that wide pointer is
/// exact. The data read is
/// observed (a branch tests it against an address no allocation has, so no thread takes it), or it
/// would go with what nothing observes.
#[test]
fn a_pointer_copied_through_an_open_private_struct_is_its_guest_address() {
    let peek = "  %peek.at = getelementptr inbounds %struct.cache, ptr %copy, i64 0, i32 1\n  \
                %peek = load i64, ptr %peek.at, align 8\n  %peek.ones = icmp eq i64 %peek, -1\n  \
                br i1 %peek.ones, label %peek.never, label %peek.go\npeek.never:\n  store i32 1, \
                ptr addrspace(1) %1, align 4\n  br label %peek.go\npeek.go:\n";
    let Some(bc) = assemble("field_atomic", &field_atomic_copied(peek)) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "field_atomic", &p, &LowerInputs::new(), &what);
        assert_eq!(uses(&plan, "access.cell.store"), 0, "{what}");
        assert_eq!(uses(&plan, "access.cell.load"), 0, "{what}");
        assert_eq!(
            uses(&plan, "access.pointer.store_pointer.arena"),
            2,
            "{what}"
        );
        assert_eq!(
            uses(&plan, "access.dynamic.load_pointer.arena"),
            1,
            "{what}"
        );
        assert_eq!(uses(&plan, "access.atomic.wide.cmpxchg"), 1, "{what}");
        check_field_atomic(&plan, &m, &what);
    }
}

/// `FIELD_ATOMIC` with its struct zero-filled by a `memset` of `len` bytes before its fields are
/// stored, as a zero-initialized struct is.
fn field_atomic_zeroed(len: u32) -> String {
    let text = FIELD_ATOMIC
        .replace(
            "  %5 = alloca %struct.cache, align 8\n",
            &format!(
                "  %5 = alloca %struct.cache, align 8\n  \
                 call void @llvm.memset.p0.i64(ptr align 8 %5, i8 0, i64 {len}, i1 false)\n"
            ),
        )
        .replace(
            "declare i32 @air.atomic.global.cmpxchg.weak.i32(",
            "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)\ndeclare i32 @air.atomic.global.cmpxchg.weak.i32(",
        );
    assert!(text.contains("@llvm.memset.p0.i64(ptr align 8 %5"));
    text
}

/// A zero fill of the whole struct before its pointers are stored writes null over both slots, not
/// data: the struct stays a forwarding cell, the pointer read back is the one stored or null, and
/// the compare-exchange through it is exact.
#[test]
fn a_pointer_parked_in_a_zero_filled_private_struct_is_exact() {
    let Some(bc) = assemble("field_atomic", &field_atomic_zeroed(16)) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "field_atomic", &p, &LowerInputs::new(), &what);
        let census = plan.census();
        assert_eq!(uses(&plan, "access.cell.load"), 1, "{what}: {census:?}");
        assert_eq!(
            uses(&plan, "access.dynamic.load_pointer.arena"),
            0,
            "{what}: {census:?}"
        );
        check_field_atomic(&plan, &m, &what);
    }
}

/// A zero fill over part of a pointer slot (4 bytes, the first slot's, which the helper reads back)
/// is a data access of a pointer's bytes: the struct is an open cell, the pointer read back its
/// guest address, and the result the same.
#[test]
fn a_zero_fill_over_part_of_a_pointer_slot_opens_the_cell() {
    let Some(bc) = assemble("field_atomic", &field_atomic_zeroed(4)) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "field_atomic", &p, &LowerInputs::new(), &what);
        let census = plan.census();
        assert_eq!(uses(&plan, "access.cell.load"), 0, "{what}: {census:?}");
        assert_eq!(
            uses(&plan, "access.dynamic.load_pointer.arena"),
            1,
            "{what}: {census:?}"
        );
        check_field_atomic(&plan, &m, &what);
    }
}

/// A private array `s` of two buffer pointers zero-filled by `memset`, the even threads storing
/// `b0` at `s[0]`, then copied whole into `c`: `c[0]` reads `b0` or the fill's null, carried by
/// the copy, and `s[1]`, never stored, the fill's null. `b1[t]` receives bit 0 for a null `c[0]`
/// and bit 1 for a null `s[1]`.
const ZERO_FILLED: &str = "  %s = alloca [2 x ptr addrspace(1)], align 8
  %c = alloca [2 x ptr addrspace(1)], align 8
  call void @llvm.memset.p0.i64(ptr align 8 %s, i8 0, i64 16, i1 false)
  %odd = and i32 %t, 1
  %even = icmp eq i32 %odd, 0
  br i1 %even, label %put, label %go
put:
  store ptr addrspace(1) %b0, ptr %s, align 8
  br label %go
go:
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %c, ptr align 8 %s, i64 16, i1 false)
  %p = load ptr addrspace(1), ptr %c, align 8
  %s1 = getelementptr inbounds [2 x ptr addrspace(1)], ptr %s, i64 0, i64 1
  %q = load ptr addrspace(1), ptr %s1, align 8
  %np = icmp eq ptr addrspace(1) %p, null
  %nq = icmp eq ptr addrspace(1) %q, null
  %xp = zext i1 %np to i32
  %xq = zext i1 %nq to i32
  %hq = shl i32 %xq, 1
  %x = or i32 %xp, %hq
  %tz = zext i32 %t to i64
  %o = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %tz
  store i32 %x, ptr addrspace(1) %o, align 4
";

/// [`ZERO_FILLED`]'s cells stay forwarding cells, and each load reads the fill's null where no
/// store wrote: the odd threads' `c[0]` and every thread's `s[1]`.
#[test]
fn a_zero_filled_pointer_slot_reads_null() {
    const N: usize = 32;
    let decls = "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)\n\
                 declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\n";
    let Some(bc) = assemble("zero_filled", &kernel("zero_filled", 2, ZERO_FILLED, decls)) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "zero_filled", &p, &LowerInputs::new(), &what);
        let census = plan.census();
        assert_eq!(
            uses(&plan, "access.dynamic.load_pointer.arena"),
            0,
            "{what}: {census:?}"
        );
        let mem = Memory {
            slots: vec![vec![0; 4 * N], vec![0; 4 * N]],
            allocs: Vec::new(),
        };
        let (res, at) = resources(&plan, &mem, N as u32);
        for out in run_orders(&m, &res, &what) {
            let o = words(&out[at.slot(1)]);
            for (t, &x) in o.iter().enumerate() {
                assert_eq!(x, if t % 2 == 0 { 2 } else { 3 }, "{what}: thread {t}");
            }
        }
    }
}

/// Pointer round trips through buffers and threadgroup memory: `b1[t]` receives the guest
/// address of `&b0[t]` (`ptrtoint`) and `b2[2t]` the pointer itself; thread 0 parks `&b0[1]` in a
/// threadgroup cell, and after a barrier every thread adds 1 through the pointer it reads back
/// from the cell and 2 through the pointer it reads back from `b2`. A null pointer stored and
/// read back is root 0: its load is contained and counted.
const ROUND_TRIP: &str = "@cell = internal addrspace(3) global ptr addrspace(1) undef, align 8

define void @round_trip(ptr addrspace(1) noundef \"air-buffer-no-alias\" %b0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %b1, ptr addrspace(1) noundef \"air-buffer-no-alias\" %b2, ptr addrspace(1) noundef \"air-buffer-no-alias\" %b3, i32 %t) {
entry:
  %tz = zext i32 %t to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %tz
  %g = ptrtoint ptr addrspace(1) %p to i64
  %q1 = getelementptr inbounds i64, ptr addrspace(1) %b1, i64 %tz
  store i64 %g, ptr addrspace(1) %q1, align 8
  %t2 = shl i64 %tz, 1
  %q2 = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %b2, i64 %t2
  store ptr addrspace(1) %p, ptr addrspace(1) %q2, align 8
  %q3 = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %q2, i64 1
  store ptr addrspace(1) null, ptr addrspace(1) %q3, align 8
  %first = icmp eq i32 %t, 0
  br i1 %first, label %park, label %go

park:
  %one = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 1
  store ptr addrspace(1) %one, ptr addrspace(3) @cell, align 8
  br label %go

go:
  call void @air.wg.barrier(i32 2, i32 1)
  %c = load ptr addrspace(1), ptr addrspace(3) @cell, align 8
  %o = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %c, i32 1, i32 0, i32 2, i1 true)
  %back = load ptr addrspace(1), ptr addrspace(1) %q2, align 8
  %o2 = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %back, i32 2, i32 0, i32 2, i1 true)
  %nul = load ptr addrspace(1), ptr addrspace(1) %q3, align 8
  %isnull = icmp eq ptr addrspace(1) %nul, null
  br i1 %isnull, label %done, label %deref

deref:
  %w = load i32, ptr addrspace(1) %nul, align 4
  br label %done

done:
  %v = phi i32 [ 0, %go ], [ %w, %deref ]
  %q4 = getelementptr inbounds i32, ptr addrspace(1) %b3, i64 %tz
  store i32 %v, ptr addrspace(1) %q4, align 4
  ret void
}

declare void @air.wg.barrier(i32, i32)
declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)

!air.kernel = !{!0}
!air.version = !{!90}
!air.language_version = !{!91}
!0 = !{ptr @round_trip, !1, !2}
!1 = !{}
!2 = !{!10, !11, !12, !13, !14}
!10 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b0\"}
!11 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 8, !\"air.arg_type_align_size\", i32 8, !\"air.arg_type_name\", !\"ulong\", !\"air.arg_name\", !\"b1\"}
!12 = !{i32 2, !\"air.buffer\", !\"air.location_index\", i32 2, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 8, !\"air.arg_type_align_size\", i32 8, !\"air.arg_type_name\", !\"ulong\", !\"air.arg_name\", !\"b2\"}
!13 = !{i32 3, !\"air.buffer\", !\"air.location_index\", i32 3, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b3\"}
!14 = !{i32 4, !\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!\"Metal\", i32 4, i32 0, i32 0}
";

/// Stored and converted pointers are guest addresses (the slot's `SlotGuestBase` plus the
/// displacement), and a pointer read back from a buffer or a threadgroup cell is read at the
/// address it holds; the null pointer read back is tested before anything reads through it, as a
/// read through it is undefined in Metal, and its thread stores 0. With every pointer store and
/// load volatile, the guest addresses are volatile accesses of the slot and the threadgroup arena,
/// and nothing else is: two words each through a storage view (where the device binds a kernel's
/// buffers) and in the arena, one `u64` each at a device address.
#[test]
fn stored_pointers_are_guest_addresses_that_resolve_back() {
    let volatile = ROUND_TRIP
        .replace(
            "  store ptr addrspace(1) ",
            "  store volatile ptr addrspace(1) ",
        )
        .replace(
            " = load ptr addrspace(1), ",
            " = load volatile ptr addrspace(1), ",
        );
    assert_eq!(volatile.matches(" volatile ptr").count(), 6);
    for (form, text, want_volatile) in [
        ("plain", ROUND_TRIP, (vec![], vec![])),
        (
            "volatile",
            volatile.as_str(),
            (vec![(WG, 2), (SB, 4)], vec![(WG, 2), (SB, 4)]),
        ),
    ] {
        let Some(bc) = assemble("round_trip", text) else {
            return;
        };
        check_round_trip(&bc, form, &want_volatile);
    }
}

fn check_round_trip(bc: &[u8], form: &str, want_volatile: &(ByClass, ByClass)) {
    const N: u32 = 32;
    for (what, p) in profiles() {
        let what = format!("{what} {form}");
        let (plan, m) = checked(bc, "round_trip", &p, &LowerInputs::new(), &what);
        // The pointers are stored into and read back from `b2`, by the form its plan gives it.
        let b2 = (plan.slots.iter().flatten())
            .find(|c| c.slot.index == 2)
            .expect("planned slot");
        let buffer = |by: &ByClass| -> ByClass {
            (by.iter())
                .map(|&(c, n)| match (c, b2.form) {
                    (SB, BufferForm::Psb) => (StorageClass::PhysicalStorageBuffer, n / 2),
                    other => (other.0, n),
                })
                .collect()
        };
        let want_volatile = (buffer(&want_volatile.0), buffer(&want_volatile.1));
        assert_eq!(volatiles(&m), want_volatile, "{what}");
        assert_eq!(uses(&plan, "access.pointer.ptrtoint"), 1, "{what}");
        // `p` is stored in its static form; the null constant, on a device with device addresses
        // (every device the one form compiles for), is the dynamic family's.
        assert_eq!(uses(&plan, "access.pointer.store_pointer"), 1, "{what}");
        assert_eq!(uses(&plan, "access.dynamic.store_pointer"), 1, "{what}");
        assert_eq!(
            uses(&plan, "access.pointer.store_pointer.arena"),
            1,
            "{what}"
        );
        assert_eq!(
            uses(&plan, "access.dynamic.load_pointer.arena"),
            1,
            "{what}"
        );
        let mem = Memory {
            slots: vec![
                vec![0; 4 * N as usize],
                vec![0; 8 * N as usize],
                vec![0; 16 * N as usize],
                vec![0xEE; 4 * N as usize],
            ],
            allocs: Vec::new(),
        };
        let (res, at) = resources(&plan, &mem, N);
        for out in run_orders(&m, &res, &what) {
            let g: Vec<u64> = out[at.slot(1)]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect();
            let want: Vec<u64> = (0..u64::from(N)).map(|t| slot_guest(0) + 4 * t).collect();
            assert_eq!(g, want, "{what}: ptrtoint");
            let stored: Vec<u64> = out[at.slot(2)]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect();
            for t in 0..N as usize {
                assert_eq!(stored[2 * t], want[t], "{what}: stored pointer {t}");
                assert_eq!(stored[2 * t + 1], 0, "{what}: stored null {t}");
            }
            let w = words(&out[at.slot(0)]);
            for (t, x) in w.iter().enumerate() {
                let cell = if t == 1 { N } else { 0 };
                assert_eq!(*x, 2 + cell, "{what}: b0[{t}]");
            }
            assert_eq!(words(&out[at.slot(3)]), vec![0; N as usize], "{what}: null");
        }
    }
}

/// A pointer stored into and loaded back from a slot reached by device address is named by that
/// reach. A `u64` atomic on the counter `b1[0]` lowers `b1` by device address, so thread `t`'s
/// store of `&b0[t]` into `b1[1 + t]` and its load back are `access.pointer.store_pointer.psb` and
/// `access.dynamic.load_pointer.psb`, never the descriptor view's names; the pointer read back
/// reaches `b0[t]`, which the thread increments, and the cell holds `b0[t]`'s guest address. A
/// profile without `u64` buffer atomics refuses naming them.
#[test]
fn pointers_through_a_slot_reached_by_device_address_are_named_psb() {
    const N: u32 = 32;
    let body = "  %tz = zext i32 %t to i64
  %p = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %tz
  %i = add i64 %tz, 1
  %cell = getelementptr inbounds i64, ptr addrspace(1) %b1, i64 %i
  store ptr addrspace(1) %p, ptr addrspace(1) %cell, align 8
  %back = load ptr addrspace(1), ptr addrspace(1) %cell, align 8
  %v = load i32, ptr addrspace(1) %back, align 4
  %v1 = add i32 %v, 1
  store i32 %v1, ptr addrspace(1) %back, align 4
  %n = atomicrmw add ptr addrspace(1) %b1, i64 1 monotonic, align 8
";
    let Some(bc) = assemble("psb_cells", &kernel("psb_cells", 2, body, "")) else {
        return;
    };
    for (what, p) in profiles() {
        if !p.fields().leaf.buffer_int64_atomics {
            let e = compile(&bc, "psb_cells", &p).expect_err("refused");
            let crate::error::Error::Unsupported(u) = e else {
                panic!("{what}: {e:?}");
            };
            assert_eq!(u.feature, crate::error::Feature::Int64Atomics, "{what}");
            continue;
        }
        let (plan, m) = checked(&bc, "psb_cells", &p, &LowerInputs::new(), &what);
        let census = plan.census();
        let exact = |key: &str| census.get(key).map_or(0, |e| e.0);
        assert_eq!(exact("access.pointer.store_pointer.psb"), 1, "{what}");
        assert_eq!(exact("access.dynamic.load_pointer.psb"), 1, "{what}");
        assert_eq!(exact("access.pointer.store_pointer"), 0, "{what}");
        assert_eq!(exact("access.dynamic.load_pointer"), 0, "{what}");
        let b1 = plan
            .slots
            .iter()
            .flatten()
            .find(|c| c.slot.index == 1)
            .expect("planned slot");
        assert_eq!(b1.form, BufferForm::Psb, "{what}");
        let mem = Memory {
            slots: vec![le_words(&[40; N as usize]), vec![0; 8 * (N as usize + 1)]],
            allocs: Vec::new(),
        };
        let (res, at) = resources(&plan, &mem, N);
        for out in run_orders(&m, &res, &what) {
            assert_eq!(words(&out[at.slot(0)]), vec![41; N as usize], "{what}: b0");
            let cells: Vec<u64> = out[at.slot(1)]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect();
            assert_eq!(cells[0], u64::from(N), "{what}: counter");
            for t in 0..N as usize {
                assert_eq!(
                    cells[1 + t],
                    slot_guest(0) + 4 * t as u64,
                    "{what}: cell {t}"
                );
            }
        }
    }
}

/// Counts by storage class.
type ByClass = Vec<(StorageClass, u32)>;

const SB: StorageClass = StorageClass::StorageBuffer;
const WG: StorageClass = StorageClass::Workgroup;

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

/// A slot bound at byte 48 of a larger allocation (the bind offset its `SlotGuestBase` carries): the
/// Metal address its pointer converts to and is stored as includes the bind offset (`guest +
/// bind_offset + offset`), an access through the slot reaches the allocation's bytes at
/// `bind_offset + offset`, and the stored pointer read back is read at the address it holds, the
/// same bytes, where an atomic and a load act. On a device that binds a kernel's buffers the slot
/// is its bound view, compiled and checked for its form; the run covers the device-address form.
#[test]
fn a_slot_bound_inside_an_allocation_stores_its_metal_address() {
    let body = "  %p = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 1
  %g = ptrtoint ptr addrspace(1) %p to i64
  store i64 %g, ptr addrspace(1) %b1, align 8
  %q = getelementptr inbounds i8, ptr addrspace(1) %b1, i64 8
  store ptr addrspace(1) %p, ptr addrspace(1) %q, align 8
  store i32 7, ptr addrspace(1) %b0, align 4
  %back = load ptr addrspace(1), ptr addrspace(1) %q, align 8
  %o = call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %back, i32 5, i32 0, i32 2, i1 true)
  %v = load i32, ptr addrspace(1) %back, align 4
  %r = getelementptr inbounds i8, ptr addrspace(1) %b1, i64 16
  store i32 %v, ptr addrspace(1) %r, align 4
";
    let decls = "declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)\n";
    let Some(bc) = assemble("bound", &kernel("bound", 2, body, decls)) else {
        return;
    };
    let binds = [Bind {
        slot: 0,
        alloc: 0,
        offset: 48,
    }];
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "bound", &p, &LowerInputs::new(), &what);
        assert_eq!(uses(&plan, "access.pointer.ptrtoint"), 1, "{what}");
        assert_eq!(uses(&plan, "access.pointer.store_pointer"), 1, "{what}");
        let b0 = plan
            .slots
            .iter()
            .flatten()
            .find(|c| c.slot.index == 0)
            .expect("planned slot");
        // A kernel's slot is its bound storage view where the device binds its buffers, else
        // its device address: the stored pointer is the Metal address either way.
        let form = match p.binds_kernel_buffers() {
            true => BufferForm::Descriptor,
            false => BufferForm::Psb,
        };
        assert_eq!(b0.form, form, "{what}");
        // The harness places a slot inside an allocation only at its device address: a bound
        // view's buffer is the binder's to place (`resources_bound`).
        if form == BufferForm::Descriptor {
            continue;
        }
        let mem = Memory {
            slots: vec![vec![0; 16], vec![0; 24]],
            allocs: vec![vec![0x11; 128]],
        };
        let (res, at) = resources_bound(&plan, &mem, 1, &binds);
        let g = alloc_guest(0) + 48 + 4;
        let mut alloc = vec![0x11u8; 128];
        alloc[48..52].copy_from_slice(&7u32.to_le_bytes());
        alloc[52..56].copy_from_slice(&0x1111_1116u32.to_le_bytes());
        let mut b1 = Vec::new();
        b1.extend_from_slice(&g.to_le_bytes());
        b1.extend_from_slice(&g.to_le_bytes());
        b1.extend_from_slice(&le_words(&[0x1111_1116, 0]));
        for out in run_orders(&m, &res, &what) {
            assert_eq!(out[at.alloc(0)], alloc, "{what}: allocation");
            assert_eq!(out[at.slot(1)], b1, "{what}: b1");
            assert_eq!(out[at.slot(0)], vec![0; 16], "{what}: b0's own buffer");
        }
    }
}

/// A buffer of bytes (an argument of alignment 1) bound at 2 past a multiple of 8, whose bytes 6 to
/// 13 hold a pointer, which lies at a multiple of 8 there: the pointer is read, and written, at
/// those bytes, though the same kernel reaches the buffer by a single byte too, and the word it
/// leads to is the one read. `engine/byte_buffer_pointers.ll`'s kernels, on the profiles that reach
/// a kernel's buffers at their device addresses.
#[test]
fn a_pointer_in_a_byte_buffer_bound_off_a_word_lies_at_its_own_bytes() {
    let bc = match llvm_assemble(&engine_dir().join("byte_buffer_pointers.ll")) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(e) => panic!("byte_buffer_pointers: {e:?}"),
    };
    let binds = [Bind {
        slot: 0,
        alloc: 0,
        offset: 2,
    }];
    let mut ran = 0;
    let mut wrong = Vec::new();
    for (what, p) in profiles() {
        if p.binds_kernel_buffers() {
            continue;
        }
        // The pointer the buffer holds, and the words it leads to.
        let (plan, m) = checked(
            &bc,
            "byte_buffer_pointer_load",
            &p,
            &LowerInputs::new(),
            &what,
        );
        let mut blob = vec![0x11u8; 32];
        blob[8..16].copy_from_slice(&alloc_guest(1).to_le_bytes());
        let mem = Memory {
            slots: vec![vec![0; 16], vec![0; 8]],
            allocs: vec![blob, le_words(&[0x1000, 0x2000])],
        };
        let (res, at) = resources_bound(&plan, &mem, 2, &binds);
        match run(&m, &Config::default(), res) {
            Ok(out) if words(&out.buffers[at.slot(1)]) == [0x1011, 0x2011] => {}
            Ok(out) => wrong.push(format!(
                "{what}: read {:x?}",
                words(&out.buffers[at.slot(1)])
            )),
            Err(e) => wrong.push(format!("{what}: the load: {e}")),
        }
        // A pointer stored there.
        let (plan, m) = checked(
            &bc,
            "byte_buffer_pointer_store",
            &p,
            &LowerInputs::new(),
            &what,
        );
        let mem = Memory {
            slots: vec![vec![0; 16], alloc_guest(1).to_le_bytes().to_vec()],
            allocs: vec![vec![0x11; 32], vec![0; 8]],
        };
        let mut want = vec![0x11u8; 32];
        want[2] = 0x5A;
        want[8..16].copy_from_slice(&alloc_guest(1).to_le_bytes());
        let (res, at) = resources_bound(&plan, &mem, 1, &binds);
        match run(&m, &Config::default(), res) {
            Ok(out) if out.buffers[at.alloc(0)] == want => {}
            Ok(out) => wrong.push(format!("{what}: stored {:x?}", out.buffers[at.alloc(0)])),
            Err(e) => wrong.push(format!("{what}: the store: {e}")),
        }
        ran += 1;
    }
    assert!(
        ran > 0,
        "no profile reaches a kernel's buffers at their device addresses"
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// `ptrtoint` to a narrower integer is the guest address truncated to that width, held as the value
/// families hold it: an `i1` is a `bool` (the address's low bit) that `zext` and `select` take, and
/// `i8`..`i32` drop the address's high word.
#[test]
fn ptrtoint_truncates_the_guest_address_to_each_width() {
    let body = "  %p4 = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 4
  %p5 = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 5
  %a = ptrtoint ptr addrspace(1) %p4 to i1
  %b = ptrtoint ptr addrspace(1) %p5 to i1
  %c = ptrtoint ptr addrspace(1) %p5 to i8
  %d = ptrtoint ptr addrspace(1) %p5 to i16
  %e = ptrtoint ptr addrspace(1) %p5 to i32
  %f = ptrtoint ptr addrspace(1) %p5 to i64
  %az = zext i1 %a to i32
  store i32 %az, ptr addrspace(1) %b1, align 4
  %bz = zext i1 %b to i32
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 1
  store i32 %bz, ptr addrspace(1) %o1, align 4
  %s = select i1 %b, i32 7, i32 9
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 2
  store i32 %s, ptr addrspace(1) %o2, align 4
  %cz = zext i8 %c to i32
  %o3 = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 3
  store i32 %cz, ptr addrspace(1) %o3, align 4
  %dz = zext i16 %d to i32
  %o4 = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 4
  store i32 %dz, ptr addrspace(1) %o4, align 4
  %o5 = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 5
  store i32 %e, ptr addrspace(1) %o5, align 4
  %o6 = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 6
  store i64 %f, ptr addrspace(1) %o6, align 8
";
    let Some(bc) = assemble("to_narrow", &kernel("to_narrow", 2, body, "")) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "to_narrow", &p, &LowerInputs::new(), &what);
        assert_eq!(uses(&plan, "access.pointer.ptrtoint"), 6, "{what}");
        let mem = Memory {
            slots: vec![vec![0; 16], vec![0xEE; 32]],
            allocs: Vec::new(),
        };
        let (res, at) = resources(&plan, &mem, 1);
        let g = slot_guest(0) + 5;
        let mut want = le_words(&[0, 1, 7, 5, 5, g as u32]);
        want.extend_from_slice(&g.to_le_bytes());
        for out in run_orders(&m, &res, &what) {
            assert_eq!(out[at.slot(1)], want, "{what}");
        }
    }
}

/// One thread moves bytes through the loaded pointers `p = b0[0]` (the allocation `a0`), `q =
/// b0[1]` (8 bytes into `b1`, so it aliases the static `b1`), and the null `b0[2]`, with the
/// `u32` lengths `b2[0..3]`: a constant word copy into `p`, a byte fill, a dynamic copy out of
/// `b1`, three `memmove`s between `b1` and `q` over their overlap (backward, forward from a
/// static source above the destination, backward into a static destination above the source:
/// the last two copy in the wrong direction unless the static side's Metal address includes its
/// `SlotGuestBase`), a dynamic copy through null, and a copy running past `a0`'s end.
const MEM_BODY: &str = "  %p = load ptr addrspace(1), ptr addrspace(1) %b0, align 8
  %qp = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 8
  %q = load ptr addrspace(1), ptr addrspace(1) %qp, align 8
  %np = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 16
  %n = load ptr addrspace(1), ptr addrspace(1) %np, align 8
  %l0 = load i32, ptr addrspace(1) %b2, align 4
  %l1p = getelementptr inbounds i32, ptr addrspace(1) %b2, i64 1
  %l1 = load i32, ptr addrspace(1) %l1p, align 4
  %l2p = getelementptr inbounds i32, ptr addrspace(1) %b2, i64 2
  %l2 = load i32, ptr addrspace(1) %l2p, align 4
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %p, ptr addrspace(1) align 4 %b1, i64 16, i1 false)
  %p16 = getelementptr inbounds i8, ptr addrspace(1) %p, i64 17
  call void @llvm.memset.p1.i64(ptr addrspace(1) align 1 %p16, i8 90, i64 7, i1 false)
  %p32 = getelementptr inbounds i8, ptr addrspace(1) %p, i64 32
  %s64 = getelementptr inbounds i8, ptr addrspace(1) %b1, i64 64
  call void @llvm.memcpy.p1.p1.i32(ptr addrspace(1) align 1 %p32, ptr addrspace(1) align 1 %s64, i32 %l0, i1 false)
  call void @llvm.memmove.p1.p1.i32(ptr addrspace(1) align 4 %q, ptr addrspace(1) align 4 %b1, i32 %l1, i1 false)
  %s16 = getelementptr inbounds i8, ptr addrspace(1) %b1, i64 16
  call void @llvm.memmove.p1.p1.i32(ptr addrspace(1) align 4 %q, ptr addrspace(1) align 4 %s16, i32 %l1, i1 false)
  %d120 = getelementptr inbounds i8, ptr addrspace(1) %b1, i64 120
  %q104 = getelementptr inbounds i8, ptr addrspace(1) %q, i64 104
  call void @llvm.memmove.p1.p1.i32(ptr addrspace(1) align 4 %d120, ptr addrspace(1) align 4 %q104, i32 %l1, i1 false)
  call void @llvm.memcpy.p1.p1.i32(ptr addrspace(1) align 1 %n, ptr addrspace(1) align 1 %b1, i32 %l2, i1 false)
";

const MEM_DECLS: &str =
    "declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
declare void @llvm.memcpy.p1.p1.i32(ptr addrspace(1), ptr addrspace(1), i32, i1)
declare void @llvm.memmove.p1.p1.i32(ptr addrspace(1), ptr addrspace(1), i32, i1)
declare void @llvm.memset.p1.i64(ptr addrspace(1), i8, i64, i1)
";

/// Memory intrinsics through loaded pointers are exact: a `memmove` between a static buffer and a
/// wide pointer into it compares their Metal addresses and copies in the direction the overlap
/// needs, and a zero-length copy through null touches nothing.
#[test]
fn memory_intrinsics_through_loaded_pointers_are_exact() {
    let Some(bc) = assemble("wide_mem", &kernel("wide_mem", 3, MEM_BODY, MEM_DECLS)) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "wide_mem", &p, &LowerInputs::new(), &what);
        // Copies into a wide pointer reach a device address at their destination, the copy from
        // `q + 104` at its source; `b1` is a bound buffer where the device binds a kernel's
        // buffers, and its own address elsewhere.
        let want: &[(&str, u32)] = match p.binds_kernel_buffers() {
            true => &[
                ("access.memcpy.dynamic.to_psb", 2),
                ("access.memcpy.to_psb", 1),
                ("access.memmove.dynamic.from_psb", 1),
                ("access.memmove.dynamic.to_psb", 2),
                ("access.memset.to_psb", 1),
            ],
            false => &[
                ("access.memcpy.dynamic.to_psb.from_psb", 2),
                ("access.memcpy.to_psb.from_psb", 1),
                ("access.memmove.dynamic.to_psb.from_psb", 3),
                ("access.memset.to_psb", 1),
            ],
        };
        assert_eq!(intrinsics(&plan), named(want), "{what}");
        let mut ptrs = vec![0u8; 24];
        ptrs[..8].copy_from_slice(&alloc_guest(0).to_le_bytes());
        ptrs[8..16].copy_from_slice(&(slot_guest(1) + 8).to_le_bytes());
        let data: Vec<u8> = (0..256u32).map(|i| (i * 7 + 3) as u8).collect();
        for (l0, l1, l2) in [(0u32, 0u32, 0u32), (5, 40, 0), (29, 64, 0)] {
            let lens = le_words(&[l0, l1, l2]);
            let mem = Memory {
                slots: vec![ptrs.clone(), data.clone(), lens],
                allocs: vec![vec![0x11; 64]],
            };
            let (res, at) = resources(&plan, &mem, 1);
            for out in run_orders(&m, &res, &what) {
                let case = format!("{what} {l0} {l1} {l2}");
                let mut a0 = vec![0x11u8; 64];
                a0[..16].copy_from_slice(&data[..16]);
                a0[17..24].fill(90);
                a0[32..32 + l0 as usize].copy_from_slice(&data[64..64 + l0 as usize]);
                assert_eq!(out[at.alloc(0)], a0, "{case}: a0");
                let mut b1 = data.clone();
                b1.copy_within(0..l1 as usize, 8);
                b1.copy_within(16..16 + l1 as usize, 8);
                b1.copy_within(112..112 + l1 as usize, 120);
                assert_eq!(out[at.slot(1)], b1, "{case}: b1");
            }
        }
    }
}

/// One thread moves bytes between the loaded pointers `p = b0[0]` (the allocation `a0`) and `q =
/// b0[1]` (the allocation `a1`) with the `i64` lengths `b1[0..3]`: a `memcpy` from `q` to `p`, a
/// `memset` at `p + 64`, and a `memmove` within `a1` from `q` to `q + 8` (backward over the
/// overlap). Every endpoint is wide.
const MEM64_BODY: &str = "  %p = load ptr addrspace(1), ptr addrspace(1) %b0, align 8
  %qp = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 8
  %q = load ptr addrspace(1), ptr addrspace(1) %qp, align 8
  %l0 = load i64, ptr addrspace(1) %b1, align 8
  %l1p = getelementptr inbounds i64, ptr addrspace(1) %b1, i64 1
  %l1 = load i64, ptr addrspace(1) %l1p, align 8
  %l2p = getelementptr inbounds i64, ptr addrspace(1) %b1, i64 2
  %l2 = load i64, ptr addrspace(1) %l2p, align 8
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 4 %p, ptr addrspace(1) align 4 %q, i64 %l0, i1 false)
  %p64 = getelementptr inbounds i8, ptr addrspace(1) %p, i64 64
  call void @llvm.memset.p1.i64(ptr addrspace(1) align 1 %p64, i8 90, i64 %l1, i1 false)
  %q8 = getelementptr inbounds i8, ptr addrspace(1) %q, i64 8
  call void @llvm.memmove.p1.p1.i64(ptr addrspace(1) align 4 %q8, ptr addrspace(1) align 4 %q, i64 %l2, i1 false)
";

const MEM64_DECLS: &str =
    "declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
declare void @llvm.memmove.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)
declare void @llvm.memset.p1.i64(ptr addrspace(1), i8, i64, i1)
";

/// An `i64` length between wide endpoints only is counted exactly in 64 bits (a wide pointer's
/// memory may hold 2³² bytes or more past it): each of the four
/// loops (the `memcpy`, the `memset`, and both directions of the `memmove`) runs a `u64` counter.
/// The copies are exact for lengths that run the tail bytes alone, whole words alone, and both.
#[test]
fn i64_lengths_between_wide_endpoints_count_in_64_bits() {
    let Some(bc) = assemble(
        "wide_mem64",
        &kernel("wide_mem64", 2, MEM64_BODY, MEM64_DECLS),
    ) else {
        return;
    };
    let mut ptrs = vec![0u8; 16];
    ptrs[..8].copy_from_slice(&alloc_guest(0).to_le_bytes());
    ptrs[8..].copy_from_slice(&alloc_guest(1).to_le_bytes());
    let a1: Vec<u8> = (0..256u32).map(|i| (i * 13 + 1) as u8).collect();
    let lengths = |l: [u64; 3]| -> Vec<u8> { l.iter().flat_map(|x| x.to_le_bytes()).collect() };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "wide_mem64", &p, &LowerInputs::new(), &what);
        assert_eq!(
            intrinsics(&plan),
            named(&[
                ("access.memcpy.dynamic.to_psb.from_psb", 1),
                ("access.memmove.dynamic.to_psb.from_psb", 1),
                ("access.memset.dynamic.to_psb", 1),
            ]),
            "{what}"
        );
        let counters = m
            .vars()
            .iter()
            .filter(|v| matches!(m.types().get(v.pointee), Ok(Type::Int { width: 64, .. })))
            .count();
        // The four loops' counters.
        assert_eq!(counters, 4, "{what}: u64 loop counters");
        for (l0, l1, l2) in [
            (0u64, 0u64, 0u64),
            (1, 1, 1),
            (3, 2, 7),
            (4, 5, 8),
            (61, 63, 101),
            (64, 64, 248),
        ] {
            let case = format!("{what} {l0} {l1} {l2}");
            let mem = Memory {
                slots: vec![ptrs.clone(), lengths([l0, l1, l2])],
                allocs: vec![vec![0x11; 128], a1.clone()],
            };
            let (res, at) = resources(&plan, &mem, 1);
            let mut a0 = vec![0x11u8; 128];
            a0[..l0 as usize].copy_from_slice(&a1[..l0 as usize]);
            a0[64..64 + l1 as usize].fill(90);
            let mut moved = a1.clone();
            moved.copy_within(0..l2 as usize, 8);
            for out in run_orders(&m, &res, &case) {
                assert_eq!(out[at.alloc(0)], a0, "{case}: a0");
                assert_eq!(out[at.alloc(1)], moved, "{case}: a1");
            }
        }
    }
}

/// A dynamic `memmove` between two static slots (which one buffer bound twice would alias) compares
/// their Metal addresses (`SlotGuestBase` plus the displacement) and is exact.
#[test]
fn a_memmove_between_static_slots_compares_metal_addresses() {
    let body = "  %l = load i32, ptr addrspace(1) %b2, align 4
  %d = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 8
  call void @llvm.memmove.p1.p1.i32(ptr addrspace(1) align 4 %d, ptr addrspace(1) align 4 %b1, i32 %l, i1 false)
";
    let decls =
        "declare void @llvm.memmove.p1.p1.i32(ptr addrspace(1), ptr addrspace(1), i32, i1)\n";
    let Some(bc) = assemble("slot_move", &kernel("slot_move", 3, body, decls)) else {
        return;
    };
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "slot_move", &p, &LowerInputs::new(), &what);
        let name = format!("access.memmove.dynamic{}", reach(&p));
        assert_eq!(intrinsics(&plan), named(&[(&name, 1)]), "{what}");
        let src: Vec<u8> = (0..64u32).map(|i| (i * 5 + 1) as u8).collect();
        for l in [0u32, 13, 56] {
            let mem = Memory {
                slots: vec![vec![0x22; 64], src.clone(), le_words(&[l])],
                allocs: Vec::new(),
            };
            let (res, at) = resources(&plan, &mem, 1);
            for out in run_orders(&m, &res, &what) {
                let mut want = vec![0x22u8; 64];
                want[8..8 + l as usize].copy_from_slice(&src[..l as usize]);
                assert_eq!(out[at.slot(0)], want, "{what} {l}");
            }
        }
    }
}

/// A long `memmove` between slots aliasing one allocation compares their Metal addresses.
/// `[[buffer(0)]]` and `[[buffer(1)]]` are bound at bytes 512 and 704 of one allocation, both
/// in the kernel's buffer form (bound views where the device binds a kernel's buffers, else device
/// addresses, the form whose copies run). The destination is 64 bytes below whichever of them
/// `b2[0]` selects (so both windows start at -64, below the bind offset) and the source is `b0`:
/// selecting `b0` needs a forward copy and selecting `b1` a backward one, each over a 300-byte
/// overlap. The direction is right only when the static address takes the selected
/// candidate's `SlotGuestBase` and recovers the negative displacement from the window start.
#[test]
fn a_memmove_between_slots_aliasing_one_allocation_is_exact() {
    let body = "  %c = load i32, ptr addrspace(1) %b2, align 4
  %first = icmp ne i32 %c, 0
  %s = select i1 %first, ptr addrspace(1) %b0, ptr addrspace(1) %b1
  %d = getelementptr inbounds i8, ptr addrspace(1) %s, i64 -64
  call void @llvm.memmove.p1.p1.i64(ptr addrspace(1) align 1 %d, ptr addrspace(1) align 1 %b0, i64 300, i1 false)
";
    let decls =
        "declare void @llvm.memmove.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)\n";
    let Some(bc) = assemble("alias_move", &kernel("alias_move", 3, body, decls)) else {
        return;
    };
    let inputs = LowerInputs::new();
    let binds = [
        Bind {
            slot: 0,
            alloc: 0,
            offset: 512,
        },
        Bind {
            slot: 1,
            alloc: 0,
            offset: 704,
        },
    ];
    let data: Vec<u8> = (0..1024u32).map(|i| (i * 7 + 3) as u8).collect();
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "alias_move", &p, &inputs, &what);
        let name = format!("access.memmove.loop{}", reach(&p));
        assert_eq!(intrinsics(&plan), named(&[(&name, 1)]), "{what}");
        let form = match p.binds_kernel_buffers() {
            true => BufferForm::Descriptor,
            false => BufferForm::Psb,
        };
        for index in [0, 1] {
            let c = plan
                .slots
                .iter()
                .flatten()
                .find(|c| c.slot.index == index)
                .expect("planned slot");
            assert_eq!(c.form, form, "{what}: b{index}");
            assert!(
                matches!(c.window, Window::Bounded { start: -64, .. }),
                "{what}: b{index} {:?}",
                c.window
            );
        }
        // Two bound views over one allocation are not modelled: the interpreter's view reads its
        // own buffer. The runs are the address form's.
        if p.binds_kernel_buffers() {
            continue;
        }
        for (first, dst) in [(1u32, 512 - 64), (0, 704 - 64)] {
            let mem = Memory {
                slots: vec![vec![0; 4], vec![0; 4], le_words(&[first])],
                allocs: vec![data.clone()],
            };
            let (res, at) = resources_bound(&plan, &mem, 1, &binds);
            let mut want = data.clone();
            want.copy_within(512..812, dst);
            for out in run_orders(&m, &res, &what) {
                assert_eq!(out[at.alloc(0)], want, "{what}: into b{}", 1 - first);
            }
        }
    }
}

/// A `memmove` of a run-time length into the bytes before `[[buffer(0)]]`'s address, from
/// `[[buffer(1)]]`, both bound inside one allocation: the destination, 64 bytes below 512, is below
/// the source at 480, so the copy over their overlap runs forward, as the two Metal addresses say.
#[test]
fn a_memmove_to_before_a_slots_address_compares_metal_addresses() {
    let body = "  %l = load i32, ptr addrspace(1) %b2, align 4
  %d = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 -64
  call void @llvm.memmove.p1.p1.i32(ptr addrspace(1) align 1 %d, ptr addrspace(1) align 1 %b1, i32 %l, i1 false)
";
    let decls =
        "declare void @llvm.memmove.p1.p1.i32(ptr addrspace(1), ptr addrspace(1), i32, i1)\n";
    let Some(bc) = assemble("before_move", &kernel("before_move", 3, body, decls)) else {
        return;
    };
    let binds = [
        Bind {
            slot: 0,
            alloc: 0,
            offset: 512,
        },
        Bind {
            slot: 1,
            alloc: 0,
            offset: 480,
        },
    ];
    let data: Vec<u8> = (0..1024u32).map(|i| (i * 7 + 3) as u8).collect();
    let mut ran = 0;
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "before_move", &p, &LowerInputs::new(), &what);
        // Two bound views over one allocation are not modelled.
        if p.binds_kernel_buffers() {
            continue;
        }
        let mem = Memory {
            slots: vec![vec![0; 4], vec![0; 4], le_words(&[300])],
            allocs: vec![data.clone()],
        };
        let (res, at) = resources_bound(&plan, &mem, 1, &binds);
        let mut want = data.clone();
        want.copy_within(480..780, 448);
        for out in run_orders(&m, &res, &what) {
            assert!(out[at.alloc(0)] == want, "{what}: the overlap was not kept");
        }
        ran += 1;
    }
    assert!(
        ran > 0,
        "no profile reaches a kernel's buffers at their device addresses"
    );
}

/// A `memmove` of a run-time length within one slot, bound at byte 512 of an allocation, one or both
/// of whose ends lie before the slot's address: into the 64 bytes before it, out of them, and
/// between two run-time displacements in both directions; and between run-time displacements from
/// that slot and from a second one, bound at byte 496 of the same allocation. Each copies its
/// overlap in the direction the two offsets give as signed displacements from their addresses, as
/// every access of a slot takes them.
#[test]
fn a_memmove_to_and_from_before_a_slots_address_keeps_its_overlap() {
    let body = "  %l = load i32, ptr addrspace(1) %b1, align 4
  %pd = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 1
  %d32 = load i32, ptr addrspace(1) %pd, align 4
  %d64 = sext i32 %d32 to i64
  %ps = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 2
  %s32 = load i32, ptr addrspace(1) %ps, align 4
  %s64 = sext i32 %s32 to i64
  %d = getelementptr inbounds i8, ptr addrspace(1) %b0, i64 TO
  %s = getelementptr inbounds i8, ptr addrspace(1) SOURCE, i64 FROM
  call void @llvm.memmove.p1.p1.i32(ptr addrspace(1) align 1 %d, ptr addrspace(1) align 1 %s, i32 %l, i1 false)
";
    let decls =
        "declare void @llvm.memmove.p1.p1.i32(ptr addrspace(1), ptr addrspace(1), i32, i1)\n";
    let binds = [(0, 512), (2, 496)].map(|(slot, offset)| Bind {
        slot,
        alloc: 0,
        offset,
    });
    let data: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
    let mut ran = 0;
    let by = [(-64i32, 0i32), (0, -64), (-101, -60), (-60, -101), (37, 90)];
    for (source, start, to, from, displacements) in [
        ("%b0", 512usize, "-64", "0", &by[..1]),
        ("%b0", 512, "0", "-64", &by[1..2]),
        ("%b0", 512, "%d64", "%s64", &by[..]),
        ("%b2", 496, "%d64", "%s64", &by[..]),
    ] {
        let body = (body.replace("TO", to).replace("FROM", from)).replace("SOURCE", source);
        let Some(bc) = assemble("own_move", &kernel("own_move", 3, &body, decls)) else {
            return;
        };
        for (what, p) in profiles() {
            let (plan, m) = checked(&bc, "own_move", &p, &LowerInputs::new(), &what);
            // A bound view inside an allocation is not modelled.
            if p.binds_kernel_buffers() {
                continue;
            }
            for &(d, s) in displacements {
                let mem = Memory {
                    slots: vec![vec![0; 4], le_words(&[300, d as u32, s as u32]), vec![0; 4]],
                    allocs: vec![data.clone()],
                };
                let (res, at) = resources_bound(&plan, &mem, 1, &binds);
                let from = start.strict_add_signed(s as isize);
                let mut want = data.clone();
                want.copy_within(from..from + 300, 512usize.strict_add_signed(d as isize));
                for out in run_orders(&m, &res, &what) {
                    assert!(
                        out[at.alloc(0)] == want,
                        "{what}: from {source} {s} to {d}: the overlap was not kept"
                    );
                }
                ran += 1;
            }
        }
    }
    assert!(
        ran > 0,
        "no profile reaches a kernel's buffers at their device addresses"
    );
}

fn fixture(stem: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&fixtures_dir().join(format!("{stem}.ll"))) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {stem}.ll: {why}"),
    }
}

/// The public fixture `kernel_escaping_pointer_integers` subtracts the integer addresses of a
/// buffer and of a pointer 12 (device) or 28 (constant) bytes into it, as `i64` and as `i32`: every
/// difference is exact.
#[test]
fn the_escaping_pointer_integers_fixture_is_exact() {
    let Some(bc) = fixture("kernel_escaping_pointer_integers") else {
        return;
    };
    let entry = "escaping_pointer_integers";
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, entry, &p, &LowerInputs::new(), &what);
        assert_eq!(uses(&plan, "access.pointer.ptrtoint"), 8, "{what}");
        let mem = Memory {
            slots: vec![vec![0; 16], vec![0; 32], vec![0xEE; 40]],
            allocs: Vec::new(),
        };
        let (res, at) = resources(&plan, &mem, 1);
        for out in run_orders(&m, &res, &what) {
            let w: Vec<u64> = out[at.slot(2)]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect();
            assert_eq!(&w[1..], &[12, 28, 12, 28], "{what}");
        }
    }
}

/// The public fixture `kernel_buffer_address_round_trip` adds a host-supplied byte offset to the
/// integer address of a `constant` buffer and reads 6-byte rows back through the pointer it makes
/// (resolved through the resident set): every row is exact.
#[test]
fn the_buffer_address_round_trip_fixture_is_exact() {
    const N: u32 = 8;
    let Some(bc) = fixture("kernel_buffer_address_round_trip") else {
        return;
    };
    let entry = "buffer_address_round_trip";
    // Rows of three `ushort`s; the kernel starts one row in.
    let rows: Vec<u8> = (0..(N + 1) * 3)
        .flat_map(|i| (0x0101u16.wrapping_mul(i as u16 + 1)).to_le_bytes())
        .chain([0; 10])
        .collect();
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, entry, &p, &LowerInputs::new(), &what);
        let mem = Memory {
            slots: vec![
                rows.clone(),
                le_words(&[6, 0, 0, 0]),
                vec![0; 4 * N as usize],
            ],
            allocs: Vec::new(),
        };
        let (res, at) = resources(&plan, &mem, N);
        for out in run_orders(&m, &res, &what) {
            let o = words(&out[at.slot(2)]);
            for (g, x) in o.iter().enumerate() {
                let field = |k: usize| {
                    let at = 6 * (g + 1) + 2 * k;
                    u32::from(u16::from_le_bytes([rows[at], rows[at + 1]]))
                };
                let want = field(0) | (field(1) << 8) | (field(2) << 16);
                assert_eq!(*x, want, "{what}: row {g}");
            }
        }
    }
}

/// The shapes of a pointer's bits through a private cell, over a wide pointer: odd threads take the
/// pointer loaded from `b1` (the guest address of `b3`), even threads `b2` itself, so the pointer
/// parked in `%s` is wide, with a dynamic and a static root. Its bits are stored
/// (`ptrtoint` + `store i64`) and read back as a pointer, stored as a pointer and read back through
/// a pointer word (`load i64` + `inttoptr`), or both; each thread then writes three times the word
/// it reads through the pointer at its index.
fn wide_bits_body(shape: &str) -> String {
    let park = match shape {
        "bits" => {
            "  %bits = ptrtoint ptr addrspace(1) %pp to i64
  store i64 %bits, ptr %s, align 8
  %p = load ptr addrspace(1), ptr %s, align 8
"
        }
        "word" => {
            "  store ptr addrspace(1) %pp, ptr %s, align 8
  %w = load i64, ptr %s, align 8
  %p = inttoptr i64 %w to ptr addrspace(1)
"
        }
        "bits_word" => {
            "  %bits = ptrtoint ptr addrspace(1) %pp to i64
  store i64 %bits, ptr %s, align 8
  %w = load i64, ptr %s, align 8
  %p = inttoptr i64 %w to ptr addrspace(1)
"
        }
        other => panic!("no shape {other}"),
    };
    format!(
        "  %s = alloca ptr addrspace(1), align 8
  %ld = load ptr addrspace(1), ptr addrspace(1) %b1, align 8
  %c = and i32 %t, 1
  %odd = icmp ne i32 %c, 0
  %pp = select i1 %odd, ptr addrspace(1) %ld, ptr addrspace(1) %b2
{park}  %i = zext i32 %t to i64
  %q = getelementptr inbounds i32, ptr addrspace(1) %p, i64 %i
  %v = load i32, ptr addrspace(1) %q, align 4
  %x = mul i32 %v, 3
  %o = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %i
  store i32 %x, ptr addrspace(1) %o, align 4
"
    )
}

/// A wide pointer's cell bytes are its guest address, which is the integer itself, so its bits
/// stored into a forwarding cell, and a pointer word read from one, take the integer path (the
/// guest address stored and loaded as data, `ptrtoint` and `inttoptr` through the root table):
/// exact in both scheduling orders.
#[test]
fn a_wide_pointers_bits_through_a_cell_are_its_guest_address() {
    const N: u32 = 32;
    for shape in ["bits", "word", "bits_word"] {
        let name = format!("wide_{shape}");
        let Some(bc) = assemble(&name, &kernel(&name, 4, &wide_bits_body(shape), "")) else {
            return;
        };
        let b2: Vec<u32> = (0..N).map(|i| i * 7 + 1).collect();
        let b3: Vec<u32> = (0..N).map(|i| i * 11 + 1000).collect();
        let want: Vec<u32> = (0..N as usize)
            .map(|t| 3 * if t % 2 == 1 { b3[t] } else { b2[t] })
            .collect();
        for (what, p) in profiles() {
            let what = format!("{shape} {what}");
            let (plan, m) = checked(&bc, &name, &p, &LowerInputs::new(), &what);
            assert_eq!(uses(&plan, "access.cell.bits"), 0, "{what}");
            assert_eq!(uses(&plan, "access.cell.word"), 0, "{what}");
            let mem = Memory {
                slots: vec![
                    vec![0; 4 * N as usize],
                    slot_guest(3).to_le_bytes().to_vec(),
                    le_words(&b2),
                    le_words(&b3),
                ],
                allocs: Vec::new(),
            };
            let (res, at) = resources(&plan, &mem, N);
            for out in run_orders(&m, &res, &what) {
                assert_eq!(words(&out[at.slot(0)]), want, "{what}");
            }
        }
    }
}

/// A loop that loads through a pointer read from a buffer, stores through it, and stores to a
/// static slot each iteration (the store that may alias anything, as far as a driver knows).
const LOOP_ACCESS: &str = "define void @loop_access(ptr addrspace(1) noundef \"air-buffer-no-alias\" %b0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %b1, i32 %t) {
entry:
  %d = load ptr addrspace(1), ptr addrspace(1) %b0, align 8
  %tz = zext i32 %t to i64
  %q = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %tz
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi i32 [ 0, %entry ], [ %acc1, %loop ]
  %k = mul i64 %i, 64
  %k2 = add i64 %k, %tz
  %p = getelementptr inbounds i32, ptr addrspace(1) %d, i64 %k2
  %v = load i32, ptr addrspace(1) %p, align 4
  %acc1 = xor i32 %acc, %v
  store i32 %acc1, ptr addrspace(1) %q, align 4
  %w = getelementptr inbounds i32, ptr addrspace(1) %p, i64 1
  store i32 %acc1, ptr addrspace(1) %w, align 4
  %i1 = add i64 %i, 1
  %done = icmp eq i64 %i1, 16
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

!air.kernel = !{!0}
!air.version = !{!90}
!air.language_version = !{!91}
!0 = !{ptr @loop_access, !1, !2}
!1 = !{}
!2 = !{!10, !11, !12}
!10 = !{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 8, !\"air.arg_type_align_size\", i32 8, !\"air.arg_type_name\", !\"ulong\", !\"air.arg_name\", !\"b0\"}
!11 = !{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"b1\"}
!12 = !{i32 2, !\"air.thread_index_in_threadgroup\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}
!90 = !{i32 2, i32 8, i32 0}
!91 = !{!\"Metal\", i32 4, i32 0, i32 0}
";

/// An access through a wide pointer reads no root entry: the pointer carries its entry's `host`
/// and `size` from where it was formed (the resident-set search, before the loop), and the sink's
/// address is read once at entry. So a loop that stores each iteration, which a driver cannot
/// prove leaves the root table alone, has no `u64` device-address load in its blocks at all
/// (the old form read `host`, `bind_offset`, `size` and the sink's `host` per access: 8 here).
#[test]
fn accesses_through_a_loaded_pointer_read_no_root_entry_in_a_loop() {
    let Some(bc) = assemble("loop_access", LOOP_ACCESS) else {
        return;
    };
    let mut reloaded = Vec::new();
    for (what, p) in profiles() {
        let (plan, m) = checked(&bc, "loop_access", &p, &LowerInputs::new(), &what);
        assert_eq!(uses(&plan, "access.dynamic.load"), 1, "{what}");
        assert_eq!(uses(&plan, "access.dynamic.store"), 1, "{what}");
        let headers: Vec<(usize, usize)> = m
            .blocks()
            .iter()
            .enumerate()
            .filter_map(|(i, b)| match b.merge {
                Some(crate::spirv::ir::Merge::Loop { merge, .. }) => Some((i, merge.index())),
                _ => None,
            })
            .collect();
        assert!(!headers.is_empty(), "{what}: no loop");
        let is_entry_load = |ptr| match m.value(ptr).and_then(|d| m.types().get(d.ty)) {
            Ok(Type::Pointer {
                class: StorageClass::PhysicalStorageBuffer,
                pointee,
            }) => matches!(m.types().get(*pointee), Ok(Type::Int { width: 64, .. })),
            _ => false,
        };
        let is_memory = |ptr| {
            matches!(
                m.value(ptr).and_then(|d| m.types().get(d.ty)),
                Ok(Type::Pointer {
                    class: StorageClass::PhysicalStorageBuffer | StorageClass::StorageBuffer,
                    ..
                })
            )
        };
        let mut kernel_loops = 0;
        for (header, merge) in headers {
            // The loop's blocks: those reached from its header short of its merge block.
            let mut seen = vec![header];
            let mut work = vec![header];
            while let Some(b) = work.pop() {
                let succ: Vec<usize> = match &m.blocks()[b].term {
                    crate::spirv::ir::Terminator::Branch(t) => vec![t.index()],
                    crate::spirv::ir::Terminator::CondBranch { t, f, .. } => {
                        vec![t.index(), f.index()]
                    }
                    crate::spirv::ir::Terminator::Switch { default, cases, .. } => {
                        let mut v = vec![default.index()];
                        v.extend(cases.iter().map(|(_, c)| c.index()));
                        v
                    }
                    _ => Vec::new(),
                };
                for s in succ {
                    if s != merge && !seen.contains(&s) {
                        seen.push(s);
                        work.push(s);
                    }
                }
            }
            let insts = || seen.iter().flat_map(|&b| &m.blocks()[b].insts);
            // The kernel's loop, which stores to memory (the resident-set search's own loop over
            // the table, which stores only its variables, is not one).
            if !insts().any(|n| matches!(&n.inst, Inst::Store { ptr, .. } if is_memory(*ptr))) {
                continue;
            }
            kernel_loops += 1;
            let loads: Vec<_> = insts()
                .filter(|n| matches!(&n.inst, Inst::Load { ptr, .. } if is_entry_load(*ptr)))
                .map(|n| {
                    // The load and the instruction that forms its pointer.
                    let formed = m.blocks().iter().flat_map(|b| &b.insts).find(
                        |d| matches!(&n.inst, Inst::Load { ptr, .. } if d.result == Some(*ptr)),
                    );
                    format!("{n:?} <- {formed:?}")
                })
                .collect();
            if !loads.is_empty() {
                reloaded.push(format!("{what}: root-entry loads in the loop: {loads:#?}"));
            }
        }
        assert_eq!(kernel_loops, 1, "{what}: the kernel's loop");
    }
    assert!(reloaded.is_empty(), "{reloaded:#?}");
}
