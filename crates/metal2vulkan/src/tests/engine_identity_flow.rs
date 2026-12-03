//! Buffer slots reached at their device addresses under the identity domains
//! (`PointerDomain::Identity` with `HandleDomain::Identity`, the runtime's default) in two
//! control-flow shapes, run on the CPU interpreter on every committed profile the identity
//! domains derive with each slot at its device address. A slot's direct base and its address are
//! made once where they dominate (`lower::access::pointer::direct_base` and `slot_address`); the
//! finalize verifier catches a use its definition does not dominate, and these answers catch a
//! wrong address. The slots lie on both sides of 2^31 and some cross 2^31 or 4 GiB inside the
//! bytes the kernel reaches, so each biased access's carry into the high word, and the bias a
//! pointer used as a value adds back, show in the answers.
//!
//! - **An irreducible cycle** (`cycle`): the entry reads slot 1, then enters a cycle of two blocks
//!   at either one, by the thread's parity, so neither block dominates the other. Slots 0, 2 and 3
//!   are first reached inside the cycle: `a` reads slot 1 and writes slot 0, `b` reads slot 2,
//!   writes slot 0, and stores the address of the slot-2 word it read to slot 3. Each thread
//!   stores every step's sum, its final sum, the block it left from, and that address.
//! - **A phi over two slots** (`merged`): one path reads slot 1 first and names slot 0, the other
//!   reads slot 0 first and names slot 1; after the merge each thread reads and writes the slot
//!   its pointer names, compares the pointer with slot 1's (equal, and unsigned less than),
//!   stores its address as two words and as a pointer, and reads slot 1 directly.
//!
//! `llvm-as` assembles the kernels; without it the tests skip visibly.

use std::collections::BTreeMap;

use super::engine_pointer_memory::{assemble, kernel};
use super::engine_word_phases::{bounds_word, identity_profiles, slot_word, ZERO_UNMAPPED};
use crate::lower::dispatch::region_bytes;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{compile_kept, link_and_validate};
use crate::spirv::interp::{run, Buffer, Config, Resources};

/// One slot's buffer: its device address, the bind offset, and its bytes before the run.
struct Slot {
    address: u64,
    bind: u64,
    bytes: Vec<u8>,
}

impl Slot {
    /// The slot's Metal address under the identity domains: its buffer's address plus the bind
    /// offset.
    fn at(&self) -> u64 {
        self.address + self.bind
    }
}

fn le_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn words(bytes: &[u8]) -> Vec<u32> {
    (bytes.as_chunks::<4>().0.iter())
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

/// `bytes` past `bind` bytes of `0xEE`, which the kernel must leave as they are.
fn bound(bind: u64, bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![0xEE; bind as usize];
    out.extend_from_slice(bytes);
    out
}

/// Compile `name` on every committed profile the identity domains derive, with each slot at its
/// device address (no descriptor, no root table), pass it through L3, and run one threadgroup of
/// `threads` threads over `slots`, pushing what the runtime pushes under the identity domains:
/// each profile's buffers after the run.
fn runs(bc: &[u8], name: &str, threads: u32, slots: &[Slot]) -> Vec<(String, Vec<Vec<u8>>)> {
    let profiles = identity_profiles();
    assert!(
        profiles.iter().any(|(stem, _)| stem == "lavapipe"),
        "lavapipe derives the identity domains"
    );
    let mut out = Vec::new();
    for (stem, p) in profiles {
        let (a, plan, module) =
            compile_kept(bc, name, &p).unwrap_or_else(|e| panic!("{stem} {name}: {e}"));
        assert!(
            a.interface.descriptors.is_empty(),
            "{stem} {name}: every slot is reached at its device address"
        );
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {name}: L3: {e}"));
        let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
        let mut read = Vec::new();
        for f in &plan.push.fields {
            let PushLoc::Push { offset } = f.loc else {
                panic!("{stem} {name}: {f:?} spilled");
            };
            let o = offset as usize;
            match f.field {
                PushField::SlotGuestBase(s) => {
                    let slot = &slots[s.index as usize];
                    push[o..o + 8].copy_from_slice(&slot_word(slot.at()).to_le_bytes());
                    read.push(s.index);
                }
                PushField::SlotBounds(s) => {
                    let slot = &slots[s.index as usize];
                    push[o..o + 8].copy_from_slice(&bounds_word(slot.bytes.len(), slot.bind));
                }
                PushField::ZeroAddress => {
                    push[o..o + 8].copy_from_slice(&ZERO_UNMAPPED.to_le_bytes())
                }
                PushField::DispatchRegion => push[o..o + 32].copy_from_slice(
                    &region_bytes([0; 3], [threads, 1, 1], [threads, 1, 1]).expect("packs"),
                ),
                _ => panic!("{stem} {name}: unexpected push field {f:?}"),
            }
        }
        read.sort();
        assert_eq!(
            read,
            (0..slots.len() as u32).collect::<Vec<_>>(),
            "{stem} {name}: each slot's address is pushed"
        );
        let res = Resources {
            buffers: (slots.iter())
                .map(|s| Buffer {
                    slot: None,
                    address: Some(s.address),
                    bytes: s.bytes.clone(),
                })
                .collect(),
            push,
            spec: BTreeMap::from(crate::pipeline::threadgroup_constants([threads, 1, 1])),
        };
        let got =
            run(&module, &Config::default(), res).unwrap_or_else(|e| panic!("{stem} {name}: {e}"));
        out.push((stem, got.buffers));
    }
    out
}

/// The threads of [`CYCLE`]'s threadgroup.
const CYCLE_THREADS: u32 = 16;
/// The words of each thread's step record in slot 0, of which a thread writes one a step.
const RECORD: usize = 8;

/// `cycle`'s body. The entry reads slot 1's word 16 (`salt`) and enters the cycle at `a` for an
/// even thread, at `b` for an odd one, with the sum `t + salt`, for `(t & 3) + 2` steps. A step of
/// `a` at step `i` adds slot 1's word `(t + i) & 15`; a step of `b` triples the sum and XORs in
/// slot 2's word `(3t + i) & 15`, and stores that word's address to slot 3's words `4t + 2` and
/// `4t + 3`. Each step stores its sum to slot 0's word `8t + i`, then passes on to the other block
/// while steps remain. The exit stores the sum and the block it left from (0 `a`, 1 `b`) to slot
/// 3's words `4t` and `4t + 1`.
const CYCLE: &str = "  %sp = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 16
  %salt = load i32, ptr addrspace(1) %sp, align 4
  %s0 = add i32 %t, %salt
  %n = and i32 %t, 3
  %steps = add i32 %n, 2
  %odd = and i32 %t, 1
  %atb = icmp ne i32 %odd, 0
  %row = shl i32 %t, 3
  %u = shl i32 %t, 2
  br i1 %atb, label %b, label %a
a:
  %ia = phi i32 [ 0, %entry ], [ %ib1, %b ]
  %sa = phi i32 [ %s0, %entry ], [ %sb1, %b ]
  %xa = add i32 %t, %ia
  %ka = and i32 %xa, 15
  %ka64 = zext i32 %ka to i64
  %pa = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %ka64
  %va = load i32, ptr addrspace(1) %pa, align 4
  %sa1 = add i32 %sa, %va
  %wa = add i32 %row, %ia
  %wa64 = zext i32 %wa to i64
  %qa = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %wa64
  store i32 %sa1, ptr addrspace(1) %qa, align 4
  %ia1 = add i32 %ia, 1
  %da = icmp uge i32 %ia1, %steps
  br i1 %da, label %done, label %b
b:
  %ib = phi i32 [ 0, %entry ], [ %ia1, %a ]
  %sb = phi i32 [ %s0, %entry ], [ %sa1, %a ]
  %tb = mul i32 %t, 3
  %xb = add i32 %tb, %ib
  %kb = and i32 %xb, 15
  %kb64 = zext i32 %kb to i64
  %pb = getelementptr inbounds i32, ptr addrspace(1) %b2, i64 %kb64
  %vb = load i32, ptr addrspace(1) %pb, align 4
  %mb = mul i32 %sb, 3
  %sb1 = xor i32 %mb, %vb
  %wb = add i32 %row, %ib
  %wb64 = zext i32 %wb to i64
  %qb = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %wb64
  store i32 %sb1, ptr addrspace(1) %qb, align 4
  %ab = ptrtoint ptr addrspace(1) %pb to i64
  %alo = trunc i64 %ab to i32
  %ash = lshr i64 %ab, 32
  %ahi = trunc i64 %ash to i32
  %u2 = add i32 %u, 2
  %u2w = zext i32 %u2 to i64
  %ql = getelementptr inbounds i32, ptr addrspace(1) %b3, i64 %u2w
  store i32 %alo, ptr addrspace(1) %ql, align 4
  %qh = getelementptr inbounds i32, ptr addrspace(1) %ql, i64 1
  store i32 %ahi, ptr addrspace(1) %qh, align 4
  %ib1 = add i32 %ib, 1
  %db = icmp uge i32 %ib1, %steps
  br i1 %db, label %done, label %a
done:
  %f = phi i32 [ %sa1, %a ], [ %sb1, %b ]
  %last = phi i32 [ 0, %a ], [ 1, %b ]
  %uw = zext i32 %u to i64
  %q0 = getelementptr inbounds i32, ptr addrspace(1) %b3, i64 %uw
  store i32 %f, ptr addrspace(1) %q0, align 4
  %q1 = getelementptr inbounds i32, ptr addrspace(1) %q0, i64 1
  store i32 %last, ptr addrspace(1) %q1, align 4
";

/// What [`CYCLE`] leaves for thread `t`, walking the cycle as the kernel does over slot 1's words
/// `w1` and slot 2's `w2`, slot 2 at Metal address `at2`: each step's sum, the final sum, the
/// block it left from, and the address of the last slot-2 word `b` read.
fn cycle_answer(t: u32, w1: &[u32], w2: &[u32], at2: u64) -> (Vec<u32>, u32, u32, u64) {
    let steps = (t & 3) + 2;
    let mut at_b = t & 1 == 1;
    let mut s = t.wrapping_add(w1[16]);
    let (mut sums, mut address) = (Vec::new(), None);
    for i in 0..steps {
        if at_b {
            let k = (3 * t + i) & 15;
            s = s.wrapping_mul(3) ^ w2[k as usize];
            address = Some(at2 + 4 * u64::from(k));
        } else {
            s = s.wrapping_add(w1[((t + i) & 15) as usize]);
        }
        sums.push(s);
        if i + 1 < steps {
            at_b = !at_b;
        }
    }
    let address = address.expect("every walk of two steps or more passes `b`");
    (sums, s, u32::from(at_b), address)
}

/// Irreducible flow under the identity domains ([`CYCLE`]): a cycle entered at either of its two
/// blocks, whose slots 0, 2 and 3 are first reached inside it, stores each thread's steps, its
/// sum, its exit and a slot-2 word's Metal address, reads its tables unchanged, and writes
/// nothing else, on every profile the identity domains derive.
#[test]
fn an_irreducible_cycle_reaches_each_slot_at_its_device_address() {
    let name = "cycle";
    let Some(bc) = assemble(name, &kernel(name, 4, CYCLE, "")) else {
        return;
    };
    let threads = CYCLE_THREADS as usize;
    let w1: Vec<u32> = (0..17u32).map(|k| 0x0100_0000 + 0x0101 * k).collect();
    let w2: Vec<u32> = (0..16u32).map(|k| 0x00AB_0000 ^ (0x01F1 * k)).collect();
    // Slot 0 just below 2^31, its records running past it; slot 1 just above 2^31; slot 2 just
    // below 6 GiB, its words crossing it, so its low word passes 2^31 inside the slot; slot 3 just
    // below 12 GiB, its answers crossing it, so its high word takes a carry.
    let slots = [
        Slot {
            address: 0x7FFF_FF00,
            bind: 0x10,
            bytes: bound(0x10, &[0xEE; 4 * RECORD * CYCLE_THREADS as usize]),
        },
        Slot {
            address: 0x8000_1000,
            bind: 0x20,
            bytes: bound(0x20, &le_words(&w1)),
        },
        Slot {
            address: 0x1_7FFF_FFC0,
            bind: 0x20,
            bytes: bound(0x20, &le_words(&w2)),
        },
        Slot {
            address: 0x2_FFFF_FFF0,
            bind: 0,
            bytes: vec![0xEE; 16 * threads],
        },
    ];
    let mut want0 = slots[0].bytes.clone();
    let mut want3 = slots[3].bytes.clone();
    for t in 0..CYCLE_THREADS {
        let (sums, sum, exit, address) = cycle_answer(t, &w1, &w2, slots[2].at());
        let record = 0x10 + 4 * RECORD * t as usize;
        want0[record..record + 4 * sums.len()].copy_from_slice(&le_words(&sums));
        let out = 16 * t as usize;
        let words = [sum, exit, address as u32, (address >> 32) as u32];
        want3[out..out + 16].copy_from_slice(&le_words(&words));
    }
    let lows: Vec<u32> = (want3.as_chunks::<16>().0.iter())
        .map(|w| u32::from_le_bytes([w[8], w[9], w[10], w[11]]))
        .collect();
    assert!(
        lows.iter().any(|&lo| lo < 1 << 31) && lows.iter().any(|&lo| lo >= 1 << 31),
        "the stored addresses' low words lie on both sides of 2^31: {lows:x?}"
    );
    for (stem, got) in runs(&bc, name, CYCLE_THREADS, &slots) {
        assert_eq!(words(&got[0]), words(&want0), "{stem}: slot 0's steps");
        assert_eq!(got[1], slots[1].bytes, "{stem}: slot 1 is only read");
        assert_eq!(got[2], slots[2].bytes, "{stem}: slot 2 is only read");
        assert_eq!(words(&got[3]), words(&want3), "{stem}: slot 3's answers");
    }
}

/// The threads of [`MERGED`]'s threadgroup.
const MERGED_THREADS: u32 = 8;

/// `merged`'s body. An even thread takes `l`, which reads slot 1's word 0 (`w`), and its pointer
/// `p` names slot 0; an odd one takes `r`, which reads slot 0's word 16, and `p` names slot 1. In
/// `m` each thread reads `p`'s word `t` (`v`), stores `t + 100` to `p`'s word `t + 8`, and stores
/// to slot 2's words `8t` on: `v`, `w`, whether `p` is slot 1's pointer, whether `p`'s word `t`
/// lies below slot 1's address, that word's address as its low and high words, and slot 1's word
/// `16 + t`, read directly. It stores the same address as a pointer to slot 3's 8 bytes `8t`.
const MERGED: &str = "  %t64 = zext i32 %t to i64
  %odd = and i32 %t, 1
  %even = icmp eq i32 %odd, 0
  br i1 %even, label %l, label %r
l:
  %kl = load i32, ptr addrspace(1) %b1, align 4
  br label %m
r:
  %e = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 16
  %kr = load i32, ptr addrspace(1) %e, align 4
  br label %m
m:
  %p = phi ptr addrspace(1) [ %b0, %l ], [ %b1, %r ]
  %w = phi i32 [ %kl, %l ], [ %kr, %r ]
  %q = getelementptr inbounds i32, ptr addrspace(1) %p, i64 %t64
  %v = load i32, ptr addrspace(1) %q, align 4
  %q8 = getelementptr inbounds i32, ptr addrspace(1) %q, i64 8
  %mark = add i32 %t, 100
  store i32 %mark, ptr addrspace(1) %q8, align 4
  %eq = icmp eq ptr addrspace(1) %p, %b1
  %lt = icmp ult ptr addrspace(1) %q, %b1
  %qi = ptrtoint ptr addrspace(1) %q to i64
  %qlo = trunc i64 %qi to i32
  %qsh = lshr i64 %qi, 32
  %qhi = trunc i64 %qsh to i32
  %t16 = add i32 %t, 16
  %t16w = zext i32 %t16 to i64
  %dp = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %t16w
  %d = load i32, ptr addrspace(1) %dp, align 4
  %row = shl i32 %t, 3
  %roww = zext i32 %row to i64
  %o0 = getelementptr inbounds i32, ptr addrspace(1) %b2, i64 %roww
  store i32 %v, ptr addrspace(1) %o0, align 4
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %o0, i64 1
  store i32 %w, ptr addrspace(1) %o1, align 4
  %eqw = zext i1 %eq to i32
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %o0, i64 2
  store i32 %eqw, ptr addrspace(1) %o2, align 4
  %ltw = zext i1 %lt to i32
  %o3 = getelementptr inbounds i32, ptr addrspace(1) %o0, i64 3
  store i32 %ltw, ptr addrspace(1) %o3, align 4
  %o4 = getelementptr inbounds i32, ptr addrspace(1) %o0, i64 4
  store i32 %qlo, ptr addrspace(1) %o4, align 4
  %o5 = getelementptr inbounds i32, ptr addrspace(1) %o0, i64 5
  store i32 %qhi, ptr addrspace(1) %o5, align 4
  %o6 = getelementptr inbounds i32, ptr addrspace(1) %o0, i64 6
  store i32 %d, ptr addrspace(1) %o6, align 4
  %cell = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %b3, i64 %t64
  store ptr addrspace(1) %q, ptr addrspace(1) %cell, align 8
";

/// A phi over two buffer slots under the identity domains ([`MERGED`]): each thread reads and
/// writes the slot its path names at its own index, compares and stores its pointer as that
/// word's Metal address, and reads slot 1 directly after, on every profile the identity domains
/// derive; nothing else is written.
#[test]
fn a_phi_over_two_slots_is_the_slot_its_path_names_and_its_metal_address() {
    let name = "merged";
    let Some(bc) = assemble(name, &kernel(name, 4, MERGED, "")) else {
        return;
    };
    let threads = MERGED_THREADS as usize;
    let w0: Vec<u32> = (0..24u32).map(|k| 0x0A00_0000 + 3 * k).collect();
    let w1: Vec<u32> = (0..24u32).map(|k| 0x0B00_0000 + 5 * k).collect();
    // Slot 0 just below 2^31, its marks past it; slot 1 just above 2^31, so a compare of their
    // biased words would answer the other way; slot 2 below 12 GiB, its rows crossing it; slot 3
    // above it, bound 8 bytes in.
    let slots = [
        Slot {
            address: 0x7FFF_FFC0,
            bind: 0x20,
            bytes: bound(0x20, &le_words(&w0)),
        },
        Slot {
            address: 0x8000_1000,
            bind: 0x10,
            bytes: bound(0x10, &le_words(&w1)),
        },
        Slot {
            address: 0x2_FFFF_FFE0,
            bind: 0,
            bytes: vec![0xEE; 32 * threads],
        },
        Slot {
            address: 0x4_0000_0000,
            bind: 8,
            bytes: vec![0xEE; 8 + 8 * threads],
        },
    ];
    let (mut want0, mut want1) = (w0.clone(), w1.clone());
    let mut want2 = slots[2].bytes.clone();
    let mut want3 = slots[3].bytes.clone();
    for t in 0..MERGED_THREADS {
        let i = t as usize;
        let even = t % 2 == 0;
        let (chosen, at) = match even {
            true => (&w0, slots[0].at()),
            false => (&w1, slots[1].at()),
        };
        let address = at + 4 * u64::from(t);
        let w = if even { w1[0] } else { w0[16] };
        let row = [
            chosen[i],
            w,
            u32::from(!even),
            u32::from(address < slots[1].at()),
            address as u32,
            (address >> 32) as u32,
            w1[16 + i],
        ];
        want2[32 * i..32 * i + 28].copy_from_slice(&le_words(&row));
        want3[8 + 8 * i..16 + 8 * i].copy_from_slice(&address.to_le_bytes());
        match even {
            true => want0[i + 8] = t + 100,
            false => want1[i + 8] = t + 100,
        }
    }
    assert!(
        (0..threads).any(|i| want2[32 * i + 12] == 1)
            && (0..threads).any(|i| want2[32 * i + 12] == 0),
        "the compare answers both ways"
    );
    for (stem, got) in runs(&bc, name, MERGED_THREADS, &slots) {
        assert_eq!(got[0], bound(0x20, &le_words(&want0)), "{stem}: slot 0");
        assert_eq!(got[1], bound(0x10, &le_words(&want1)), "{stem}: slot 1");
        assert_eq!(words(&got[2]), words(&want2), "{stem}: slot 2's rows");
        assert_eq!(got[3], want3, "{stem}: slot 3's pointers");
    }
}
