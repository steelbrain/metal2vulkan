//! A union of pointers into thread, threadgroup, device and constant memory, beside a tag that says
//! which it holds (`canon::pointer_unions`): each pointer is read and written through as what it was
//! put there, chosen among others, listed, copied whole and passed on.
//!
//! Each `pu_` kernel of the owned fixture `shader_programs/pointer_unions`, optimized and not,
//! passes L3 and runs on the CPU interpreter on each profile, over the words a model of it here
//! gives, which the conformance case `unions-of-pointers` compares with Metal's.
//!
//! The module of `VIEW` is the optimized form of a choice between two views, in which no memory
//! holds the pointers: the device address is an integer made a thread pointer, and one of a device
//! again. All 64 of its bits come back.

use std::collections::BTreeMap;

use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::sym::SpecKey;
use crate::pipeline::testing::{
    compile, engine_dir, interp_buffer, kernel_meta, le_words, link_and_validate, llvm_assemble,
    llvm_assemble_text, profile, typed_module, HEADER,
};
use crate::spirv::interp::{run, Config, Order, Resources, SubgroupSize};
use crate::spirv::testing::refuses_threadgroup_memory;

const PROFILES: [&str; 3] = ["moltenvk-m3", "lavapipe", "runtime-floor"];

const THREADS: usize = 8;

/// `count` words of the row `seed`.
fn words(seed: u32, count: u32) -> Vec<u32> {
    (0..count)
        .map(|i| {
            (i + seed)
                .wrapping_mul(0x9e37_79b1)
                .rotate_left((i + seed) % 32)
        })
        .collect()
}

/// The words of the kernels' buffer 1, the first [`THREADS`] of them each a thread's own.
fn given() -> Vec<u32> {
    words(1, 48)
}

/// Kernel `name` over [`given`] on every profile that takes threadgroup memory, in both orders of
/// the threads: `out`'s words, one a thread.
fn answers(bc: &[u8], name: &str) -> Vec<(String, Vec<u32>)> {
    let mut all = Vec::new();
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        let a = match compile(bc, name, &p) {
            Err(e) if refuses_threadgroup_memory(&e, &p) => continue,
            a => a.unwrap_or_else(|e| panic!("{stem} {name}: {e}")),
        };
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {name}: L3: {e}"));
        let (plan, m) = typed_module(bc, name, &p).expect("module");
        let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut spec = BTreeMap::from(crate::pipeline::threadgroup_constants([
            THREADS as u32,
            1,
            1,
        ]));
        spec.insert(SpecKey::TgLength(0), 16 * THREADS as u64);
        let res = Resources {
            buffers: vec![
                interp_buffer(0, vec![0; 4 * THREADS]),
                interp_buffer(1, bytes(&given())),
                interp_buffer(2, bytes(&words(100, 16))),
            ],
            push: super::identity_harness::push_block(&plan, super::identity_harness::no_region),
            spec,
        };
        let res = super::identity_harness::bind(&m, res, &BTreeMap::new());
        for order in [Order::Forward, Order::Reverse] {
            let cfg = Config {
                subgroup: SubgroupSize::W32,
                order,
                ..Config::default()
            };
            let ran = run(&m, &cfg, res.clone());
            let ran = ran.unwrap_or_else(|e| panic!("{stem} {name}: {e:?}"));
            all.push((format!("{stem} {order:?}"), le_words(&ran.buffers[0])));
        }
    }
    assert!(!all.is_empty(), "{name}: no profile took it");
    all
}

/// What kernel `name` writes for thread `t`.
fn want(name: &str, t: usize) -> u32 {
    let (given, table) = (given(), words(100, 16));
    let w = given[t];
    let bits = |at: u32, mask: u32| (w >> at & mask) as usize;
    let sum = |a: u32, b: u32| a.wrapping_mul(31).wrapping_add(b);
    match name {
        "pu_named" => {
            let (kind, i) = (bits(2, 3), bits(0, 3));
            let views = [
                w.wrapping_add(i as u32 + 1),
                w ^ (16 << i),
                given[8 + i],
                table[4 + i],
            ];
            sum(views[kind], kind as u32)
        }
        "pu_chosen" => match (bits(0, 1), bits(1, 1)) {
            (1, i) => w.wrapping_mul(3 + 2 * i as u32),
            (_, i) => given[16 + i],
        },
        "pu_listed" => {
            let read = |kind: usize, i: usize| match kind {
                0 => w.wrapping_add(11 + 2 * i as u32),
                1 => w.wrapping_add(17 + 2 * i as u32),
                2 => given[20 + i],
                _ => table[8 + i],
            };
            sum(read(bits(0, 3), bits(6, 1)), read(bits(4, 3), 1))
        }
        "pu_changed" => {
            let run = |x: u32, y: u32| (0..3).fold(y, |y, _| y.wrapping_mul(3).wrapping_add(x));
            match bits(0, 1) {
                1 => run(w.wrapping_add(5), 9),
                _ => run(w, 7),
            }
        }
        _ => match (bits(0, 1), bits(1, 1), bits(2, 1)) {
            (0, ..) => 3,
            (_, 0, i) => w.wrapping_add(23 + 6 * i as u32),
            (.., i) => given[24 + i],
        },
    }
}

#[test]
fn a_pointer_is_read_through_as_what_it_was_put_there() {
    for fixture in ["pointer_unions", "pointer_unions_o0"] {
        let path = engine_dir().join(format!("../shader_programs/{fixture}.ll"));
        let bc = llvm_assemble(&path);
        for name in [
            "pu_named",
            "pu_chosen",
            "pu_listed",
            "pu_changed",
            "pu_absent",
        ] {
            let want: Vec<u32> = (0..THREADS).map(|t| want(name, t)).collect();
            for (at, got) in answers(&bc, name) {
                assert_eq!(got, want, "{name} of {fixture} on {at}");
            }
        }
    }
}

/// `View v = w & 1 ? thread_view : device_view; v.kind ? v.own[i] : v.made[i]`, as Metal's compiler
/// optimizes it: buffer 0 takes the word read, buffer 1 holds each thread's `w` and, 16 words on,
/// what the device view shows.
const VIEW: &str = "\
define void @k(ptr addrspace(1) %out, ptr addrspace(1) %in, i32 %t) {
entry:
  %own = alloca [2 x i32], align 4
  %tid = zext i32 %t to i64
  %from = getelementptr inbounds i32, ptr addrspace(1) %in, i64 %tid
  %w = load i32, ptr addrspace(1) %from, align 4
  %x = mul i32 %w, 3
  store i32 %x, ptr %own, align 4
  %y = mul i32 %w, 5
  %second = getelementptr inbounds [2 x i32], ptr %own, i64 0, i64 1
  store i32 %y, ptr %second, align 4
  %made = getelementptr inbounds i32, ptr addrspace(1) %in, i64 16
  %bits = ptrtoint ptr addrspace(1) %made to i64
  %far = inttoptr i64 %bits to ptr
  %odd = and i32 %w, 1
  %near = icmp ne i32 %odd, 0
  %view = select i1 %near, ptr %own, ptr %far
  %half = lshr i32 %w, 1
  %at = and i32 %half, 1
  %i = zext i32 %at to i64
  br i1 %near, label %thread, label %device
thread:
  %p = getelementptr inbounds i32, ptr %view, i64 %i
  %a = load i32, ptr %p, align 4
  br label %done
device:
  %back = ptrtoint ptr %view to i64
  %q = inttoptr i64 %back to ptr addrspace(1)
  %r = getelementptr inbounds i32, ptr addrspace(1) %q, i64 %i
  %b = load i32, ptr addrspace(1) %r, align 4
  br label %done
done:
  %v = phi i32 [ %a, %thread ], [ %b, %device ]
  %to = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %tid
  store i32 %v, ptr addrspace(1) %to, align 4
  ret void
}
";

#[test]
fn a_device_address_held_as_a_thread_pointer_keeps_its_64_bits() {
    let bc = llvm_assemble_text(&format!("{HEADER}\n{VIEW}\n{}", kernel_meta("k", 2)));
    let want: Vec<u32> = (0..THREADS).map(|t| want("pu_chosen", t)).collect();
    for (at, got) in answers(&bc, "k") {
        assert_eq!(got, want, "{at}");
    }
}

/// A kernel with a slot, declared by `slot` and named `at`, in which it keeps the address `near` of
/// its word or that of a word of the buffer, as the word says; `moved` moves the slot, and the
/// pointer is read back from `from` and read through as what it was.
fn kept(at: &str, near: (&str, &str), moved: &str, from: &str) -> Vec<u8> {
    let (declared, space) = near;
    let globals = "\
@near = internal addrspace(3) global [8 x i32] undef, align 4
@slot = internal addrspace(3) global [8 x i64] undef, align 8
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)";
    llvm_assemble_text(&format!(
        "{HEADER}
{globals}
define void @k(ptr addrspace(1) %out, ptr addrspace(1) %in, i32 %t) {{
entry:
  %a = alloca [2 x i64], align 8
  %b = alloca [2 x i64], align 8
  %tid = zext i32 %t to i64
  %shared = getelementptr inbounds [8 x i64], ptr addrspace(3) @slot, i64 0, i64 %tid
  %from = getelementptr inbounds i32, ptr addrspace(1) %in, i64 %tid
  %w = load i32, ptr addrspace(1) %from, align 4
  %near = {declared}
  %x = mul i32 %w, 3
  store i32 %x, ptr{space} %near, align 4
  %made = getelementptr inbounds i32, ptr addrspace(1) %in, i64 16
  %odd = and i32 %w, 1
  %is = icmp ne i32 %odd, 0
  br i1 %is, label %put, label %other
put:
  store ptr{space} %near, {at}, align 8
  br label %go
other:
  store ptr addrspace(1) %made, {at}, align 8
  br label %go
go:
  {moved}
  br i1 %is, label %read, label %far
read:
  %p = load ptr{space}, {from}, align 8
  %pv = load i32, ptr{space} %p, align 4
  br label %done
far:
  %q = load ptr addrspace(1), {from}, align 8
  %qv = load i32, ptr addrspace(1) %q, align 4
  br label %done
done:
  %v = phi i32 [ %pv, %read ], [ %qv, %far ]
  %to = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %tid
  store i32 %v, ptr addrspace(1) %to, align 4
  ret void
}}
{}",
        kernel_meta("k", 2)
    ))
}

/// A thread's own word, and its word of threadgroup memory.
const OWN: (&str, &str) = ("alloca i32, align 4", "");
const SHARED: (&str, &str) = (
    "getelementptr inbounds [8 x i32], ptr addrspace(3) @near, i64 0, i64 %tid",
    " addrspace(3)",
);

/// A slot is copied whole into another in thread memory, and one is kept in threadgroup memory.
#[test]
fn a_slot_is_copied_and_kept_in_threadgroup_memory() {
    let copied = "call void @llvm.memcpy.p0.p0.i64(ptr %b, ptr %a, i64 16, i1 false)";
    let shared = "ptr addrspace(3) %shared";
    let given = given();
    let want: Vec<u32> = (given.iter().take(THREADS))
        .map(|&w| {
            if w & 1 == 1 {
                w.wrapping_mul(3)
            } else {
                given[16]
            }
        })
        .collect();
    for (what, bc) in [
        ("own", kept("ptr %a", OWN, copied, "ptr %b")),
        ("shared", kept("ptr %a", SHARED, copied, "ptr %b")),
        ("in threadgroup memory", kept(shared, SHARED, "", shared)),
    ] {
        for (at, got) in answers(&bc, "k") {
            assert_eq!(got, want, "{what} {at}");
        }
    }
    // A thread pointer in threadgroup memory is one no other thread may read through: refused.
    let e = compile(
        &kept(shared, OWN, "", shared),
        "k",
        &profile("lavapipe").expect("profile"),
    );
    let e = e.expect_err("a thread pointer in threadgroup memory");
    assert!(e.to_string().contains("PointerStore"), "{e}");
}

/// The kernel of [`VIEW`] with the pointer handed on in a structure's value, one of two that
/// `choice` chooses between.
fn handed(choice: &str) -> Result<Vec<(String, Vec<u32>)>, String> {
    let view = "  %view = select i1 %near, ptr %own, ptr %far\n";
    let module = VIEW.replace(view, choice);
    assert_ne!(module, VIEW);
    let bc = llvm_assemble_text(&format!("{HEADER}\n{module}\n{}", kernel_meta("k", 2)));
    let p = profile("lavapipe").expect("profile");
    compile(&bc, "k", &p).map_err(|e| e.to_string())?;
    Ok(answers(&bc, "k"))
}

/// A view handed on as a structure's value is read as what was put there. Where the run chooses
/// between two such values, the pointer is not followed: refused, by name.
#[test]
fn a_view_in_a_structures_value_is_what_was_put_there() {
    let want: Vec<u32> = (0..THREADS).map(|t| want("pu_chosen", t)).collect();
    let put = "  %one = select i1 %near, ptr %own, ptr %far
  %s = insertvalue { i32, { ptr } } poison, ptr %one, 1, 0
  %t2 = insertvalue { i32, { ptr } } %s, i32 7, 0
  %u = extractvalue { i32, { ptr } } %t2, 1
  %view = extractvalue { ptr } %u, 0
";
    for (at, got) in handed(put).expect("a view put into a structure") {
        assert_eq!(got, want, "{at}");
    }
    let chosen = "  %s = insertvalue { ptr, i32 } poison, ptr %own, 0
  %f = insertvalue { ptr, i32 } poison, ptr %far, 0
  %u = select i1 %near, { ptr, i32 } %s, { ptr, i32 } %f
  %view = extractvalue { ptr, i32 } %u, 0
";
    match handed(chosen) {
        Ok(all) => assert!(all.iter().all(|(_, got)| *got == want), "{all:?}"),
        Err(e) => assert!(e.contains("DereferenceLoadedPointer"), "{e}"),
    }
}

/// A kernel without a union, one of whose functions reads a pointer at an address in either of two
/// structures: they hold pointers into different memories at one place, and none at a place that
/// address may be. No pointer in it is held as an integer, so it announces none.
#[test]
fn two_structures_an_address_may_be_in_are_no_union() {
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/functions_handed.ll"));
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        match compile(&bc, "handed_2", &p) {
            Err(e) if refuses_threadgroup_memory(&e, &p) => {}
            Err(e) => panic!("{stem}: {e}"),
            Ok(a) => assert!(
                !a.precision.contains(&PrecisionNote::ThreadPointerBits),
                "{stem}: {:?}",
                a.precision
            ),
        }
    }
}
