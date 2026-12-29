//! Arrays of small structures in thread memory, reached at places only the run knows, whose
//! elements hold numbers beside pointers no memory holds, end to end.
//!
//! The owned fixture `shader_programs/object_arrays` puts pointers into threadgroup memory, and
//! pointers to objects of the thread, into elements at run-time places, moves elements whole, and
//! takes the pointers out again. Such a cell folds (`memory::provenance::cells`, **Folded cells**).
//! Each `oa_` kernel passes L3 and runs on the CPU interpreter on each profile, over the words a
//! model of it here gives, which the conformance case `pointers-in-arrays-of-structs` compares with
//! Metal's. Each `oe_` kernel reads a pointer's bytes as numbers and is refused.
//!
//! The owned fixture `shader_programs/chosen_places` reads and stores such pointers at one of two
//! places the run chooses, which lie at different offsets of different objects: each object's
//! pointers are followed at its own offset. Its `cp_` and `ce_` kernels are held likewise, the
//! case `pointers-at-chosen-places` being the one compared with Metal.
//!
//! The owned fixture `shader_programs/packed_objects` puts such pointers behind a byte into the
//! elements of arrays of packed structures, so none starts at a multiple of its size; the case
//! `pointers-in-packed-structures` compares its `po_` kernels with Metal.
//!
//! The kernels of [`reached`] hold the fold to what it knows: which bytes an access covers, and
//! which steps are whole elements.

use std::collections::BTreeMap;

use crate::error::{AccessCause, Cause, Error};
use crate::pipeline::sym::SpecKey;
use crate::pipeline::testing::{
    compile, engine_dir, interp_buffer, kernel_meta, le_words, link_and_validate, llvm_assemble,
    llvm_assemble_text, profile, typed_module, HEADER,
};
use crate::spirv::interp::{run, Config, Order, Resources, SubgroupSize};
use crate::spirv::testing::refuses_threadgroup_memory;

/// Device addresses alone (`moltenvk-m3`, `runtime-floor`) and with bound buffers (`lavapipe`).
const PROFILES: [&str; 3] = ["moltenvk-m3", "lavapipe", "runtime-floor"];

const THREADS: u32 = 8;

fn fixture(name: &str) -> Vec<u8> {
    llvm_assemble(&engine_dir().join(format!("../shader_programs/{name}.ll")))
}

/// The words the kernels are given.
fn given() -> Vec<u32> {
    (0..32u32)
        .map(|i| (i + 1).wrapping_mul(0x9e37_79b1).rotate_left(i))
        .collect()
}

/// Kernel `name` over `given` on every profile that takes threadgroup memory: `out`'s words, one a
/// thread, in both orders of the threads.
fn answers(bc: &[u8], name: &str, given: &[u32]) -> Vec<(&'static str, Vec<u32>)> {
    let mut all = Vec::new();
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        let a = match compile(bc, name, &p) {
            Err(e) if refuses_threadgroup_memory(&e, &p) => continue,
            a => a.unwrap_or_else(|e| panic!("{stem} {name}: {e}")),
        };
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {name}: L3: {e}"));
        let (plan, m) = typed_module(bc, name, &p).expect("module");
        let mut spec = BTreeMap::from(crate::pipeline::threadgroup_constants([THREADS, 1, 1]));
        spec.insert(SpecKey::TgLength(0), 4 * 32 * u64::from(THREADS));
        let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let out = vec![0; THREADS as usize];
        let res = Resources {
            buffers: vec![
                interp_buffer(0, bytes(&out)),
                interp_buffer(1, bytes(given)),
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
            all.push((stem, le_words(&ran.buffers[0])));
        }
    }
    assert!(!all.is_empty(), "{name}: no profile took it");
    all
}

/// The refusal of kernel `name` on every profile that takes threadgroup memory: of a store of a
/// pointer into memory that cannot hold it, or of an operation through one read there.
fn refused(bc: &[u8], name: &str) {
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        match compile(bc, name, &p) {
            Err(e) if refuses_threadgroup_memory(&e, &p) => {}
            Err(Error::Unsupported(u)) => assert!(
                matches!(
                    u.cause,
                    Some(Cause::Access(
                        AccessCause::PointerStore | AccessCause::Operation
                    ))
                ),
                "{stem} {name}: {:?}",
                u.cause
            ),
            Err(e) => panic!("{stem} {name}: {e}"),
            Ok(_) => panic!("{stem} {name}: made"),
        }
    }
}

/// A thread of a kernel: its words of `given`, of threadgroup memory, and its sum.
struct Thread<'a> {
    given: &'a [u32],
    tid: u32,
    w: u32,
    mine: [u32; 32],
    sum: u32,
}

impl Thread<'_> {
    fn new(given: &[u32], tid: u32) -> Thread<'_> {
        let word = |i: u32| given[((tid + i) & 31) as usize].wrapping_mul(5);
        Thread {
            given,
            tid,
            w: given[tid as usize],
            mine: std::array::from_fn(|i| word(i as u32).wrapping_add(i as u32)),
            sum: 0,
        }
    }

    /// `w`'s bits from `at` on that `mask` keeps.
    fn bits(&self, at: u32, mask: u32) -> usize {
        ((self.w >> at) & mask) as usize
    }

    fn add(&mut self, value: u32) {
        self.sum = self.sum.wrapping_mul(31).wrapping_add(value);
    }
}

fn kinds(t: &mut Thread<'_>) {
    let mut list = [(0, 0); 4];
    for i in 0..4 {
        list[(i as u32).wrapping_add(t.w) as usize & 3] = (100 * i as u32 + t.tid, 8 * i);
    }
    for i in 0..4 {
        let (kind, mine) = list[t.bits(2 * i, 3)];
        t.add(kind.wrapping_add(t.mine[mine + t.bits(8 + 3 * i, 7)]));
        t.mine[mine] = t.mine[mine].wrapping_add(7);
    }
}

fn places(t: &mut Thread<'_>) {
    let mut kept: [[u32; 8]; 2] = [
        std::array::from_fn(|i| t.given[i] ^ t.w),
        std::array::from_fn(|i| t.given[i + 8].wrapping_add(t.w)),
    ];
    // The kit's place in `mine`, its own words and its turn; and the element's words.
    let kits = [(0, 0, 1), (16, 1, 2)];
    let ats = [(1, 2), (0, 4)];
    let (one, other) = (t.bits(0, 1), t.bits(1, 1));
    let (of, from) = ats[one];
    let at = &mut kept[of][from + t.bits(2, 3)];
    *at = at.wrapping_add(9);
    t.add(t.mine[kits[one].0 + t.bits(4, 15)].wrapping_add(one as u32 + 1));
    let (_, own, turn) = kits[other];
    t.add(kept[own][t.bits(8, 7)].wrapping_add(turn));
    let (of, from) = ats[other];
    t.add(kept[of][from + t.bits(11, 3)]);
}

fn stack(t: &mut Thread<'_>) {
    let mut list = Vec::new();
    t.sum = t.tid;
    for i in 0..12 {
        if t.bits(i, 1) != 0 && list.len() < 4 {
            list.push(t.bits(i + 4, 15));
        } else if let Some(at) = list.pop() {
            t.add(t.mine[at + i as usize]);
        }
    }
    t.add(list.len() as u32);
}

fn packs(t: &mut Thread<'_>) {
    let mut kinds: [[u32; 3]; 2] =
        std::array::from_fn(|p| std::array::from_fn(|i| (10 * p + i) as u32));
    for i in 0..5 {
        let p = t.bits(i, 1);
        let at = (t.w >> (i + 5)) as usize % (p + 2);
        let mine = 8 * p + 4 * at;
        t.add(kinds[p][at].wrapping_add(t.mine[mine + t.bits(i, 7)]));
        kinds[p][at] += 3;
    }
}

fn wide(t: &mut Thread<'_>) {
    let mut list: [[u32; 4]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| t.given[4 * i + j]));
    for i in 0..4 {
        let at = (t.w >> i) as usize % 3;
        let word = &mut list[at][t.bits(i + 3, 3)];
        *word = word.wrapping_add(t.mine[5 * at + t.bits(i, 7)]);
        t.add(list[at][t.bits(i + 6, 3)]);
    }
}

fn moved(t: &mut Thread<'_>) {
    let mut list = [0usize; 4];
    for i in 0..4 {
        list[(i + (t.w >> 3) as usize) & 3] = i;
    }
    for i in 0..3 {
        list.swap(t.bits(i, 3), t.bits(i + 5, 3));
    }
    let again: [usize; 4] = std::array::from_fn(|i| list[(i + t.w as usize) & 3]);
    for i in 0..4 {
        let one = again[t.bits(2 * i as u32, 3)];
        let kept = t.given[one + i].wrapping_add(3 * (one + i) as u32);
        t.add(
            t.mine[7 * one + i]
                .wrapping_add(kept)
                .wrapping_add(10 + one as u32),
        );
    }
}

fn rows(t: &mut Thread<'_>) {
    for i in 0..4 {
        let at = t.bits(i, 1) + 2 * ((t.w >> (i + 2)) as usize % 3);
        t.add((20 + at as u32).wrapping_mul(t.mine[4 * at + t.bits(i + 9, 7)]));
    }
}

fn put(t: &mut Thread<'_>) {
    // Each structure's place in `mine`, and its number.
    let (mut a, mut b) = ((0, 1u32), (8, 2u32));
    for i in 0..4 {
        let to = 4 * i as usize + t.bits(0, 15);
        *(if t.bits(i, 1) != 0 {
            &mut a.0
        } else {
            &mut b.0
        }) = to;
        *(if t.bits(i + 1, 1) != 0 {
            &mut a.1
        } else {
            &mut b.1
        }) += 3;
        let (one, other) = (t.mine[a.0 + t.bits(i, 3)], t.mine[b.0 + t.bits(i + 2, 3)]);
        t.add(
            one.wrapping_add(other.wrapping_mul(7))
                .wrapping_add(a.1 + 5 * b.1),
        );
    }
}

fn elements(t: &mut Thread<'_>) {
    let kept: [[u32; 8]; 2] = [
        std::array::from_fn(|i| t.given[i] ^ t.w),
        std::array::from_fn(|i| t.given[i + 8].wrapping_add(t.w)),
    ];
    // Which kit an element names, and where its own pointer goes.
    let places = [(t.bits(3, 1), 1, 4), (1, 0, 3)];
    for i in 0..4 {
        let element = t.bits(i, 1);
        let (kit, of, from) = places[element];
        let word = match t.bits(2 * i, 1) {
            0 => kept[of][from + t.bits(2 * i + 1, 3)],
            _ => kept[kit][t.bits(2 * i + 1, 3)],
        };
        let mine = t.mine[16 * kit + t.bits(2 * i + 3, 7)];
        t.add(word.wrapping_add(mine).wrapping_add(1 + element as u32));
    }
}

fn maybe(t: &mut Thread<'_>) {
    let kept: [u32; 8] = std::array::from_fn(|i| t.given[i] ^ t.w);
    t.sum = t.w & 255;
    for i in 0..4 {
        if t.bits(i, 1) != 0 {
            t.sum = t.sum.wrapping_mul(5).wrapping_add(kept[i as usize]);
            continue;
        }
        let word = t.mine[t.bits(0, 15) + t.bits(i, 7)];
        let behind = kept[2 + t.bits(i + 3, 3)].wrapping_add(t.w >> 9);
        t.add(word.wrapping_add(behind));
    }
}

fn walk(t: &mut Thread<'_>) {
    for i in 0..1 + (t.w >> 4) % 3 {
        let mine = t.mine[8 * i as usize + t.bits(3 * i, 7)];
        t.add(mine.wrapping_add(10 * i + t.tid));
    }
}

type Model = fn(&mut Thread<'_>);

/// Each kernel's words are its model's.
#[test]
fn pointers_in_arrays_of_structures_come_back_from_their_elements() {
    let kernels: [(&str, Model); 7] = [
        ("oa_kinds", kinds),
        ("oa_places", places),
        ("oa_stack", stack),
        ("oa_packs", packs),
        ("oa_wide", wide),
        ("oa_moved", moved),
        ("oa_rows", rows),
    ];
    as_modelled("object_arrays", &kernels);
}

/// The words of each of `kernels` of fixture `name` are its model's.
fn as_modelled(name: &str, kernels: &[(&str, Model)]) {
    let (bc, given) = (fixture(name), given());
    for &(name, model) in kernels {
        let want: Vec<u32> = (0..THREADS)
            .map(|tid| {
                let mut t = Thread::new(&given, tid);
                model(&mut t);
                t.sum
            })
            .collect();
        for (stem, got) in answers(&bc, name, &given) {
            assert_eq!(got, want, "{stem} {name}");
        }
    }
}

/// A pointer read or stored at one of two places, at different offsets of different objects, is
/// that object's.
#[test]
fn a_pointer_at_a_chosen_place_is_its_object_s() {
    as_modelled(
        "chosen_places",
        &[
            ("cp_put", put),
            ("cp_elements", elements),
            ("cp_walk", walk),
            ("cp_maybe", maybe),
        ],
    );
    refused(&fixture("chosen_places"), "ce_bytes");
}

/// The words a packed link's pointers name: its tag, and where in `mine`, `kept` and `given` they
/// point.
type Link = (u32, usize, usize, usize);

fn read(t: &Thread<'_>, kept: &[u32; 8], (tag, mine, own, far): Link, from: u32) -> u32 {
    let mine = t.mine[mine + t.bits(from, 7)].wrapping_mul(3);
    let own = kept[own + t.bits(from + 3, 3)].wrapping_mul(5);
    let far = t.given[far + t.bits(from + 5, 3)].wrapping_mul(7);
    (tag.wrapping_add(mine).wrapping_add(own)).wrapping_add(far)
}

/// `w`'s bits from `at` on, modulo 3.
fn third(t: &Thread<'_>, at: u32) -> usize {
    ((t.w >> at) % 3) as usize
}

fn links(t: &mut Thread<'_>) {
    let mut kept: [u32; 8] = std::array::from_fn(|i| t.given[i] ^ t.w);
    let mut links = [(0, 0, 0, 0); 3];
    for i in 0..3 {
        links[(i + t.bits(0, 3)) % 3] = (100 + i as u32, 8 * i, 4 * (i & 1), 4 * i);
    }
    for i in 0..3 {
        let at = third(t, 4 * i);
        let link: Link = links[at];
        let value = read(t, &kept, link, 5 * i + 8);
        t.add(value);
        let own = &mut kept[link.2 + t.bits(i, 3)];
        *own = own.wrapping_add(9);
        let mine = link.1 + t.bits(i + 2, 7);
        t.mine[mine] = t.mine[mine].wrapping_add(11);
        links[at].0 += 3;
    }
}

fn shelf(t: &mut Thread<'_>) {
    let kept: [u32; 8] = std::array::from_fn(|i| t.given[i + 8].wrapping_add(t.w));
    let mut links = [(0, 0, 0, 0); 2];
    for i in 0..2 {
        links[i ^ t.bits(0, 1)] = (50 + i as u32, 16 * i, 4 * i, 8 * i);
    }
    links[t.bits(1, 1)].0 = 7;
    links[t.bits(2, 1)].3 = 20;
    t.sum = t.w >> 9;
    for i in 0..2 {
        let value = read(t, &kept, links[t.bits(3 + i, 1)], 7 * i + 5);
        t.add(value);
    }
}

fn moved_links(t: &mut Thread<'_>) {
    let mut kept: [u32; 8] = std::array::from_fn(|i| t.given[i + 16] ^ t.w);
    let mut links: [Link; 3] = std::array::from_fn(|i| (10 * i as u32, 8 * i, 2 * i, 9 * i));
    let held = links[third(t, 2)];
    links[third(t, 5)] = held;
    kept[held.2 + 1] = t.w >> 3;
    let (one, other) = (links[third(t, 8)], held);
    let (one, other) = (read(t, &kept, one, 11), read(t, &kept, other, 13));
    t.add(one);
    t.add(other);
}

/// No pointer of a packed structure starts at a multiple of its size, and neither do the elements
/// of an array of them. In an array inside another's elements, places that repeat at every byte are
/// not told apart, and the store of a pointer is refused.
#[test]
fn pointers_in_arrays_of_packed_structures_come_back_from_their_elements() {
    let kernels: [(&str, Model); 3] = [
        ("po_links", links),
        ("po_shelf", shelf),
        ("po_moved", moved_links),
    ];
    for name in ["packed_objects", "packed_objects_o0"] {
        as_modelled(name, &kernels);
        refused(&fixture(name), "pe_nested");
    }
}

/// A number over the pointer's bytes, elements read as ones of another size, and part of an element
/// copied by its bytes: each is refused, as no place of the element holds the pointer alone.
#[test]
fn a_pointer_s_bytes_read_as_numbers_are_refused() {
    let bc = fixture("object_arrays");
    for name in ["oe_union", "oe_cast", "oe_bytes"] {
        refused(&bc, name);
    }
}

/// A kernel over `list`, four elements of 24 bytes: `10 + i`, a pointer to word `i` of `@g`, and
/// one to word `16 + i`; `@g`'s words are their places. `reach` computes `%v`, the thread's word,
/// from `%k`, the thread's index and 3, and `%kk`, it in 64 bits.
fn reached(reach: &str) -> Vec<u8> {
    let mut fill = String::new();
    for i in 0..4 {
        fill.push_str(&format!(
            "  %n{i} = getelementptr inbounds [4 x %E], ptr %list, i64 0, i64 {i}, i32 0\n  \
             store i32 {}, ptr %n{i}, align 8\n  \
             %p{i} = getelementptr inbounds [4 x %E], ptr %list, i64 0, i64 {i}, i32 1\n  \
             store ptr addrspace(3) getelementptr inbounds ([32 x i32], ptr addrspace(3) @g, i64 0, \
             i64 {i}), ptr %p{i}, align 8\n  \
             %q{i} = getelementptr inbounds [4 x %E], ptr %list, i64 0, i64 {i}, i32 2\n  \
             store ptr addrspace(3) getelementptr inbounds ([32 x i32], ptr addrspace(3) @g, i64 0, \
             i64 {}), ptr %q{i}, align 8\n",
            10 + i,
            16 + i,
        ));
    }
    let meta = kernel_meta("reached", 2);
    let text = format!(
        "{HEADER}%E = type {{ i32, ptr addrspace(3), ptr addrspace(3) }}\n\
         %P = type {{ [2 x ptr addrspace(3)], i32 }}\n\
         %A = type {{ i32, ptr addrspace(3) }}\n%B = type {{ [4 x %A], [3 x %E] }}\n\
         @g = internal addrspace(3) global [32 x i32] undef, align 4\n\
         declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\n\
         define void @reached(ptr addrspace(1) noundef \"air-buffer-no-alias\" %b0, \
         ptr addrspace(1) noundef \"air-buffer-no-alias\" %b1, i32 %t) {{\nentry:\n  \
         %list = alloca [4 x %E], align 8\n  %again = alloca [4 x %E], align 8\n{fill}  \
         %k = and i32 %t, 3\n  %kk = zext i32 %k to i64\n  %tt = zext i32 %t to i64\n  \
         %own = getelementptr inbounds [32 x i32], ptr addrspace(3) @g, i64 0, i64 %tt\n  \
         store i32 %t, ptr addrspace(3) %own, align 4\n{reach}  \
         %o = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %tt\n  \
         store i32 %v, ptr addrspace(1) %o, align 4\n  ret void\n}}\n\n{meta}"
    );
    llvm_assemble_text(&text)
}

/// The number and the pointer of the element at `%e`, which `at` computes: the thread's word is the
/// number, and the pointer's place in it is read as itself.
fn element(at: &str) -> Vec<u8> {
    reached(&format!(
        "{at}  %n = load i32, ptr %e, align 8\n  \
         %mp = getelementptr inbounds i8, ptr %e, i64 8\n  \
         %m = load ptr addrspace(3), ptr %mp, align 8\n  \
         %mi = getelementptr inbounds i32, ptr addrspace(3) %m, i64 0\n  \
         store i32 77, ptr addrspace(3) %mi, align 4\n  \
         %v = add i32 %n, 0\n"
    ))
}

/// Which steps are whole elements. A product of 32 bits that may wrap is a multiple of 8 alone,
/// and so is a 64-bit product where the address may leave the object; both are refused. The same
/// products that cannot wrap, and steps down from the last element, name whole elements.
#[test]
fn a_step_that_may_wrap_is_no_whole_number_of_elements() {
    let whole = [
        (
            "a product of 32 bits that cannot wrap",
            "  %by = mul nuw i32 %k, 24\n  %w = zext i32 %by to i64\n  \
             %e = getelementptr inbounds i8, ptr %list, i64 %w\n",
            false,
        ),
        (
            "a 64-bit index inside the object",
            "  %h = urem i64 %tt, 4\n  %e = getelementptr inbounds %E, ptr %list, i64 %h\n",
            false,
        ),
        (
            "an index extended from 32 bits, whatever the address says",
            "  %e = getelementptr %E, ptr %list, i64 %kk\n",
            false,
        ),
        (
            "steps down",
            "  %d = sub nsw i32 0, %k\n  %w = sext i32 %d to i64\n  \
             %last = getelementptr inbounds [4 x %E], ptr %list, i64 0, i64 3\n  \
             %e = getelementptr inbounds %E, ptr %last, i64 %w\n",
            true,
        ),
    ];
    for (what, at, down) in whole {
        let of = |t: u32| if down { 3 - (t & 3) } else { t & 3 };
        let want: Vec<u32> = (0..THREADS).map(|t| 10 + of(t)).collect();
        for (stem, got) in answers(&element(at), "reached", &given()) {
            assert_eq!(got, want, "{stem}: {what}");
        }
    }
    let part = [
        "  %by = mul i32 %k, 24\n  %w = zext i32 %by to i64\n  \
         %e = getelementptr inbounds i8, ptr %list, i64 %w\n",
        "  %h = urem i64 %tt, 4\n  %e = getelementptr %E, ptr %list, i64 %h\n",
        "  %e = getelementptr inbounds i64, ptr %list, i64 %kk\n",
    ];
    for at in part {
        refused(&element(at), "reached");
    }
}

/// A pointer that is null in every run, and what is read through it behind a test no run passes: the
/// load is one no run reaches, and the pointer it would give is null too.
#[test]
fn a_pointer_read_through_null_alone_is_one_no_run_reads() {
    let through = |other: &str| {
        reached(&format!(
            "  %cell = alloca ptr, align 8\n  %low = trunc i32 %t to i1\n  \
             br i1 %low, label %one, label %two\none:\n  \
             store ptr null, ptr %cell, align 8\n  br label %both\ntwo:\n  \
             store ptr {other}, ptr %cell, align 8\n  br label %both\nboth:\n  \
             %e = load ptr, ptr %cell, align 8\n  %set = icmp ne ptr %e, null\n  \
             br i1 %set, label %some, label %end\nsome:\n  \
             %mp = getelementptr inbounds %E, ptr %e, i64 0, i32 1\n  \
             %m = load ptr addrspace(3), ptr %mp, align 8\n  \
             %first = getelementptr inbounds [32 x i32], ptr addrspace(3) @g, i64 0, i64 1\n  \
             %same = icmp eq ptr addrspace(3) %m, %first\n  \
             %found = select i1 %same, i32 5, i32 6\n  br label %end\nend:\n  \
             %v = phi i32 [ 4, %both ], [ %found, %some ]\n"
        ))
    };
    let want: Vec<u32> = (0..THREADS).map(|t| 4 + (1 - (t & 1))).collect();
    for (stem, got) in answers(&through("%n1"), "reached", &given()) {
        assert_eq!(got, want, "{stem}");
    }
    for (stem, got) in answers(&through("null"), "reached", &given()) {
        assert_eq!(got, vec![4; THREADS as usize], "{stem}");
    }
}

/// Which bytes an access covers: a load of an element's number and the bytes beside it keeps clear
/// of its pointers, one that goes on into them, or from the end of an element on, does not; a copy
/// of a whole element moves its pointers, one that starts inside an element and ends in the next is
/// refused.
#[test]
fn an_access_covers_its_whole_width_of_an_element() {
    let e = "  %e = getelementptr inbounds [4 x %E], ptr %list, i64 0, i64 %kk\n";
    let clear = format!(
        "{e}  %two = load <2 x i32>, ptr %e, align 8\n  %v = extractelement <2 x i32> %two, i32 0\n"
    );
    let moved = format!(
        "{e}  %to = getelementptr inbounds [4 x %E], ptr %again, i64 0, i64 %kk\n  \
         call void @llvm.memcpy.p0.p0.i64(ptr align 8 %to, ptr align 8 %e, i64 24, i1 false)\n  \
         %mp = getelementptr inbounds %E, ptr %to, i64 0, i32 2\n  \
         %m = load ptr addrspace(3), ptr %mp, align 8\n  \
         store i32 77, ptr addrspace(3) %m, align 4\n  %v = load i32, ptr %to, align 8\n"
    );
    let want: Vec<u32> = (0..THREADS).map(|t| 10 + (t & 3)).collect();
    for reach in [&clear, &moved] {
        for (stem, got) in answers(&reached(reach), "reached", &given()) {
            assert_eq!(got, want, "{stem}: {reach}");
        }
    }
    let into = format!(
        "{e}  %four = load <4 x i32>, ptr %e, align 8\n  \
         %v = extractelement <4 x i32> %four, i32 0\n"
    );
    let over = "  %b = urem i32 %t, 3\n  %bb = zext i32 %b to i64\n  \
                %l = getelementptr inbounds [4 x %E], ptr %list, i64 0, i64 %bb, i32 2\n  \
                %on = getelementptr inbounds i8, ptr %l, i64 8\n  \
                %four = load <4 x i32>, ptr %on, align 8\n  \
                %v = extractelement <4 x i32> %four, i32 0\n";
    let across = "  %b = urem i32 %t, 3\n  %bb = zext i32 %b to i64\n  \
                  %from = getelementptr inbounds [4 x %E], ptr %list, i64 0, i64 %bb, i32 1\n  \
                  %to = getelementptr inbounds [4 x %E], ptr %again, i64 0, i64 %bb, i32 1\n  \
                  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %to, ptr align 8 %from, i64 24, \
                  i1 false)\n  \
                  %m = load ptr addrspace(3), ptr %to, align 8\n  \
                  %v = load i32, ptr addrspace(3) %m, align 4\n";
    for reach in [&into, over, across] {
        refused(&reached(reach), "reached");
    }
}

/// `%w0` to `%w3`, places in `@g` of the thread's own, which hold 200 to 203.
fn own_words() -> String {
    let mut words = String::new();
    for c in 0..4 {
        words.push_str(&format!(
            "  %at{c} = add i64 %tt, {}\n  \
             %w{c} = getelementptr inbounds [32 x i32], ptr addrspace(3) @g, i64 0, i64 %at{c}\n  \
             store i32 {}, ptr addrspace(3) %w{c}, align 4\n",
            8 * c,
            200 + c,
        ));
    }
    words
}

/// A store of a pointer at a run-time place of a list inside an element, `%j` of two: the thread's
/// word tells of the element's number, of the first pointer of the other element, and of the
/// element's pointer `%j` or `%j - 2`. `at` computes `%s`, the place the store writes, from `%i`,
/// the element, `%other`, the other one, and `%u`, the thread's index by 2, up to 3.
fn listed(at: &str) -> Vec<u8> {
    let mut fill = own_words() + "  %packs = alloca [2 x %P], align 8\n";
    for c in 0..4 {
        fill.push_str(&format!(
            "  %s{c} = getelementptr inbounds [2 x %P], ptr %packs, i64 0, i64 {}, i32 0, i64 {}\n  \
             store ptr addrspace(3) %w{c}, ptr %s{c}, align 8\n",
            c / 2,
            c % 2,
        ));
    }
    for i in 0..2 {
        fill.push_str(&format!(
            "  %l{i} = getelementptr inbounds [2 x %P], ptr %packs, i64 0, i64 {i}, i32 1\n  \
             store i32 {}, ptr %l{i}, align 8\n",
            100 + i,
        ));
    }
    let word = |name: &str, i: &str, j: &str| {
        format!(
            "  %{name}s = getelementptr inbounds [2 x %P], ptr %packs, i64 0, i64 {i}, i32 0, \
             i64 {j}\n  \
             %{name}p = load ptr addrspace(3), ptr %{name}s, align 8\n  \
             %{name} = load i32, ptr addrspace(3) %{name}p, align 4\n"
        )
    };
    reached(&format!(
        "{fill}  %i32 = and i32 %t, 1\n  %i = zext i32 %i32 to i64\n  \
         %other = xor i64 %i, 1\n  %u32 = lshr i32 %t, 1\n  %u = zext i32 %u32 to i64\n  \
         %low = and i64 %u, 1\n{at}  store ptr addrspace(3) %w1, ptr %s, align 8\n  \
         %np = getelementptr inbounds [2 x %P], ptr %packs, i64 0, i64 %i, i32 1\n  \
         %n = load i32, ptr %np, align 8\n{}{}  \
         %far = mul i32 %theirs, 1000\n  %near = mul i32 %ours, 1000000\n  \
         %sum = add i32 %far, %near\n  %v = add i32 %sum, %n\n",
        word("theirs", "%other", "0"),
        word("ours", "%i", "%low"),
    ))
}

/// A run-time index into a list inside an element stays in that list. Where the access goes
/// straight to the element's address, one past the list reaches nothing: neither the number behind
/// the list nor the next element's pointers. Where the address is chosen first, nothing holds the
/// access to the list, so the kernel is refused unless the index is one of the list's in every
/// run.
#[test]
fn an_index_past_a_list_inside_an_element_reaches_no_neighbour() {
    let place = |to: &str, j: &str| {
        format!(
            "  %{to} = getelementptr inbounds [2 x %P], ptr %packs, i64 0, i64 %i, i32 0, i64 {j}\n"
        )
    };
    let chosen = |j: &str| {
        format!(
            "{}  %b = getelementptr inbounds [2 x %P], ptr %packs, i64 0, i64 %other, i32 0, i64 1\n  \
             %first = icmp ult i32 %t, 4\n  %s = select i1 %first, ptr %a, ptr %b\n",
            place("a", j)
        )
    };
    let want: Vec<u32> = (0..THREADS)
        .map(|t| {
            let (i, low) = (t & 1, t >> 1 & 1);
            let ours = if t < 4 { 201 } else { 200 + 2 * i + low };
            1_000_000 * ours + 1000 * (200 + 2 * (1 - i)) + 100 + i
        })
        .collect();
    for at in [place("s", "%u"), chosen("%low")] {
        for (stem, got) in answers(&listed(&at), "reached", &given()) {
            assert_eq!(got, want, "{stem}: {at}");
        }
    }
    refused(&listed(&chosen("%u")), "reached");
}

/// An element copied whole over the one beside it, a store through the pointer the copy holds, and
/// a read by an index of its own: the number and the pointer of each element stay together.
#[test]
fn an_element_copied_at_a_run_time_index_is_read_by_another() {
    let mut reach = own_words();
    for i in 0..4 {
        reach.push_str(&format!(
            "  store ptr addrspace(3) %w{i}, ptr %p{i}, align 8\n"
        ));
    }
    let element = |name: &str, index: &str, field: u32| {
        format!(
            "  %{name} = getelementptr inbounds [4 x %E], ptr %list, i64 0, i64 {index}, \
             i32 {field}\n"
        )
    };
    reach.push_str("  %beside = xor i64 %kk, 1\n  %u = lshr i64 %tt, 1\n  %j = and i64 %u, 3\n");
    reach.push_str(&element("from", "%kk", 0));
    reach.push_str(&element("to", "%beside", 0));
    reach.push_str(
        "  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %to, ptr align 8 %from, i64 24, i1 false)\n",
    );
    reach.push_str(&element("tp", "%beside", 1));
    reach.push_str(
        "  %held = load ptr addrspace(3), ptr %tp, align 8\n  \
         store i32 500, ptr addrspace(3) %held, align 4\n",
    );
    reach.push_str(&element("jn", "%j", 0));
    reach.push_str(&element("jp", "%j", 1));
    reach.push_str(
        "  %n = load i32, ptr %jn, align 8\n  \
         %other = load ptr addrspace(3), ptr %jp, align 8\n  \
         %word = load i32, ptr addrspace(3) %other, align 4\n  \
         %far = mul i32 %word, 1000\n  %v = add i32 %far, %n\n",
    );
    let want: Vec<u32> = (0..THREADS)
        .map(|t| {
            let (k, j) = (t & 3, t >> 1 & 3);
            let from = if j == k ^ 1 { k } else { j };
            let word = if from == k { 500 } else { 200 + from };
            1000 * word + 10 + from
        })
        .collect();
    for (stem, got) in answers(&reached(&reach), "reached", &given()) {
        assert_eq!(got, want, "{stem}");
    }
}

/// A structure of two arrays whose elements differ in size. An access of one array's element keeps
/// to it; one that may be in either array has no place in an element of one, and is refused.
#[test]
fn an_access_in_either_of_two_arrays_is_refused() {
    let mut fill = own_words() + "  %both = alloca %B, align 8\n";
    for (array, elements, first) in [(0, 4, 20), (1, 3, 30)] {
        for i in 0..elements {
            let word = if array == 0 { i } else { 3 - i };
            fill.push_str(&format!(
                "  %n{array}{i} = getelementptr inbounds %B, ptr %both, i64 0, i32 {array}, \
                 i64 {i}, i32 0\n  store i32 {}, ptr %n{array}{i}, align 8\n  \
                 %p{array}{i} = getelementptr inbounds %B, ptr %both, i64 0, i32 {array}, \
                 i64 {i}, i32 1\n  store ptr addrspace(3) %w{word}, ptr %p{array}{i}, align 8\n",
                first + i,
            ));
        }
    }
    fill.push_str(
        "  %third = urem i32 %t, 3\n  %j = zext i32 %third to i64\n  \
         %a = getelementptr inbounds %B, ptr %both, i64 0, i32 0, i64 %kk\n  \
         %b = getelementptr inbounds %B, ptr %both, i64 0, i32 1, i64 %j\n",
    );
    let read = |of: &str| {
        format!(
            "  %{of}n = load i32, ptr %{of}, align 8\n  \
             %{of}at = getelementptr inbounds i8, ptr %{of}, i64 8\n  \
             %{of}p = load ptr addrspace(3), ptr %{of}at, align 8\n  \
             %{of}w = load i32, ptr addrspace(3) %{of}p, align 4\n  \
             %{of}h = mul i32 %{of}w, 100\n  %{of}v = add i32 %{of}h, %{of}n\n"
        )
    };
    let each = format!(
        "{fill}{}{}  %far = mul i32 %av, 100000\n  %v = add i32 %far, %bv\n",
        read("a"),
        read("b")
    );
    let want: Vec<u32> = (0..THREADS)
        .map(|t| {
            let (i, j) = (t & 3, t % 3);
            let (a, b) = (100 * (200 + i) + 20 + i, 100 * (203 - j) + 30 + j);
            a.wrapping_mul(100_000).wrapping_add(b)
        })
        .collect();
    for (stem, got) in answers(&reached(&each), "reached", &given()) {
        assert_eq!(got, want, "{stem}");
    }
    let either = format!(
        "{fill}  %first = icmp ult i32 %t, 4\n  %s = select i1 %first, ptr %a, ptr %b\n{}  \
         %v = add i32 %sv, 0\n",
        read("s")
    );
    refused(&reached(&either), "reached");
}
