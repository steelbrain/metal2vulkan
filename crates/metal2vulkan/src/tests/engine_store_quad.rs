//! Four 4-byte stores at consecutive words of one buffer (`lower::access::quad`), from the owned
//! fixture `engine/split_store_tail`: a row of `float`s written four at a time from a `float4`.
//!
//! - `sst_block` writes the four in one block; `sst_split` writes the first in one block and the
//!   other three in the block its branch takes where the row holds all four, the other way writing
//!   the next two or the next one under guards of its own.
//! - Under the identity domains, which order no lanes (`lower::simd::lockstep`), each kernel on
//!   every committed profile stores the four as one 16-byte store where the first word's address
//!   is a multiple of 16, and as the four word stores elsewhere: one `uvec4` store, through the
//!   slot's `uvec4` view where the kernel binds its buffers (`DeviceProfile::binds_kernel_buffers`)
//!   and at its device address elsewhere, beside the word stores of the other arm and of the
//!   kernel's other ways.
//! - Under the descriptor profiles, whose lockstep order puts a barrier between each two of the
//!   stores, the stores stay words: a quad never moves a store past a barrier.
//! - On the interpreter, which traps a device-address access its `Aligned` operand does not divide,
//!   with `out` bound at offsets 0, 4, 8 and 12 and rows of 5 to 8 `float`s (so rows start at every
//!   residue of 16), every word of `out` is the one the kernel's stores leave there, in each form.
//!
//! `llvm-as` assembles the fixture; without it the tests skip visibly.

use std::collections::BTreeMap;

use super::engine_access::{assemble_file, check_l3, eight_threads, kslot, profiles, views_of};
use super::engine_word_phases::{
    bound_identity_profiles, bounds_word, identity_profiles, slot_word, ZERO_UNMAPPED,
};
use crate::device::profile::DeviceProfile;
use crate::lower::dispatch::region_bytes;
use crate::lower::select::Plan;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::typed_module;
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::ir::{Inst, StorageClass, Type, TypedModule};

/// The fixture and its two kernels.
const FIXTURE: &str = "split_store_tail";
const KERNELS: [&str; 2] = ["sst_split", "sst_block"];

/// Threads of the run: one threadgroup of [`eight_threads`].
const THREADS: u32 = 8;
/// `d`: the threads of a row; with 2, thread `g` writes row `g / 2` at column `4 (g % 2)`.
const D: u32 = 2;
/// What `out` holds before the run, each word, and the bytes before its bind offset.
const SENTINEL: u32 = 0xEEEE_EEEE;
/// The buffers' device addresses: `in`, `out` and the arguments, each a multiple of 16.
const ADDRESSES: [u64; 3] = [0x1_0000_0000, 0x2_0000_1000, 0x3_0000_2000];

/// The word stores of kernel `k` beside its one 16-byte store: the quad's other arm, and
/// `sst_split`'s first word where the row holds fewer than four, then its two and its one.
fn word_stores(k: &str) -> usize {
    match k {
        "sst_split" => 4 + 1 + 2 + 1,
        _ => 4,
    }
}

/// The stores of `m` into buffer memory (a descriptor view or a device address): those of a 4-lane
/// vector, and all the others.
fn stores(m: &TypedModule) -> (usize, usize) {
    let mut wide = 0;
    let mut other = 0;
    for n in m.blocks().iter().flat_map(|b| &b.insts) {
        let Inst::Store { ptr, value, .. } = &n.inst else {
            continue;
        };
        let place = m.value(*ptr).expect("a store's pointer").ty;
        if !matches!(
            m.types().get(place),
            Ok(Type::Pointer {
                class: StorageClass::StorageBuffer | StorageClass::PhysicalStorageBuffer,
                ..
            })
        ) {
            continue;
        }
        let ty = m.value(*value).expect("a stored value").ty;
        match m.types().get(ty).expect("its type") {
            Type::Vector { len: 4, .. } => wide += 1,
            _ => other += 1,
        }
    }
    (wide, other)
}

/// `in[g]`: four distinct `float`s per thread.
fn input(g: u32) -> [f32; 4] {
    let g = g as f32;
    [
        10.0 * g + 1.0,
        10.0 * g + 2.0,
        10.0 * g + 3.0,
        10.0 * g + 4.0,
    ]
}

/// The words of `out` (rows of `w`) after kernel `k` with row length `w`, from [`SENTINEL`]: the
/// MSL's own stores.
fn reference(k: &str, w: u32) -> Vec<u32> {
    let rows = THREADS / D;
    let mut out = vec![SENTINEL; (rows * w) as usize];
    for g in 0..THREADS {
        let (row, col) = (g / D, (g % D) << 2);
        let i = (row * w + col) as usize;
        let lanes = match k {
            "sst_block" if (col | 3) < w => 4,
            "sst_block" => 0,
            _ if col >= w => 0,
            _ => (w - col).min(4) as usize,
        };
        for (l, x) in input(g).iter().take(lanes).enumerate() {
            out[i + l] = x.to_bits();
        }
    }
    out
}

/// Kernel `k`'s module `m` (planned as `plan`) run once on the interpreter over [`THREADS`] threads
/// with rows of `w` `float`s, `out` bound at offset `bind` of its buffer: `out`'s words from its
/// bind offset. Each buffer is both its slot's descriptor range, from its first byte, and the
/// memory at its device address ([`ADDRESSES`]), so either form reads the same bytes: the slot's
/// residual is its bind offset, and its address the buffer's plus that.
fn run_out(plan: &Plan, m: &TypedModule, w: u32, bind: u32) -> Result<Vec<u32>, String> {
    let words = (THREADS / D * w) as usize;
    let args: Vec<u8> = [w, D, 0, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let input: Vec<u8> = (0..THREADS)
        .flat_map(input)
        .flat_map(f32::to_le_bytes)
        .collect();
    let mut out: Vec<u8> = vec![0xEE; bind as usize];
    out.extend((0..words).flat_map(|_| SENTINEL.to_le_bytes()));
    while !out.len().is_multiple_of(16) {
        out.push(0xEE);
    }
    let binds = [0u32, bind, 0];
    let contents = [input, out, args];
    let mut push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    let region = region_bytes([0; 3], [THREADS, 1, 1], [THREADS, 1, 1]).expect("packs");
    for f in &plan.push.fields {
        let PushLoc::Push { offset } = f.loc else {
            return Err(format!("{f:?} spilled"));
        };
        let o = offset as usize;
        let slot = |s: u32| s as usize;
        match f.field {
            PushField::SlotBindOffset(s) => {
                push[o..o + 4].copy_from_slice(&binds[slot(s.index)].to_le_bytes());
            }
            PushField::SlotGuestBase(s) => {
                let at = ADDRESSES[slot(s.index)] + u64::from(binds[slot(s.index)]);
                push[o..o + 8].copy_from_slice(&slot_word(at).to_le_bytes());
            }
            PushField::SlotBounds(s) => {
                let bounds =
                    bounds_word(contents[slot(s.index)].len(), binds[slot(s.index)].into());
                push[o..o + 8].copy_from_slice(&bounds);
            }
            PushField::ZeroAddress => push[o..o + 8].copy_from_slice(&ZERO_UNMAPPED.to_le_bytes()),
            PushField::DispatchRegion => push[o..o + 32].copy_from_slice(&region),
            _ => return Err(format!("unexpected push field {f:?}")),
        }
    }
    let res = Resources {
        buffers: (0..3u32)
            .zip(contents)
            .map(|(i, bytes)| Buffer {
                slot: Some(kslot(i)),
                address: Some(ADDRESSES[i as usize]),
                bytes,
            })
            .collect(),
        push,
        spec: eight_threads(),
    };
    let got = run(m, &Config::default(), res).map_err(|e| format!("{e:?}"))?;
    let at = bind as usize;
    Ok(got.buffers[1][at..at + 4 * words]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect())
}

/// Every word of `out` is kernel `k`'s at each bind offset and row length, on `p`'s module `m`.
fn check_values(what: &str, k: &str, plan: &Plan, m: &TypedModule) {
    for w in 5..=8u32 {
        for bind in [0u32, 4, 8, 12] {
            let got = run_out(plan, m, w, bind)
                .unwrap_or_else(|e| panic!("{what} w={w} bind={bind}: {e}"));
            assert_eq!(got, reference(k, w), "{what} w={w} bind={bind}");
        }
    }
}

/// Every committed profile under the identity domains, each at its device addresses and, where it
/// answers the bound form's query, with its kernel buffers bound.
fn identity_forms() -> Vec<(String, DeviceProfile)> {
    let bound = bound_identity_profiles()
        .into_iter()
        .filter(|(_, p)| p.binds_kernel_buffers())
        .map(|(s, p)| (format!("{s} bound"), p));
    let by_address = identity_profiles()
        .into_iter()
        .map(|(s, p)| (format!("{s} by address"), p));
    by_address.chain(bound).collect()
}

/// Under the identity domains, each kernel's four stores of one row's `float`s are one 16-byte
/// store where their first word's address is a multiple of 16, and four word stores elsewhere, on
/// every committed profile in each form: the module stores one 4-lane vector beside the word
/// stores of the other arm and of the kernel's other ways, `out` has its word view and its `uvec4`
/// view where the kernel binds its buffers (none at its device address), and on the interpreter
/// every word of `out` is the kernel's.
#[test]
fn four_word_stores_of_one_block_are_one_sixteen_byte_store_where_aligned() {
    let Some(bc) = assemble_file(FIXTURE) else {
        return;
    };
    let forms = identity_forms();
    assert!(
        forms.iter().any(|(s, _)| s.ends_with(" bound")),
        "a profile binds its kernel buffers"
    );
    let mut seen = BTreeMap::new();
    for (what, p) in &forms {
        for k in KERNELS {
            let what = format!("{what} {k}");
            check_l3(&bc, k, p, &what);
            let (plan, m) = typed_module(&bc, k, p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(
                stores(&m),
                (1, word_stores(k)),
                "{what}: (vector, word) stores"
            );
            let views = if p.binds_kernel_buffers() { 2 } else { 0 };
            assert_eq!(views_of(&m, 1), views, "{what}: views of out");
            *seen.entry(views).or_insert(0) += 1;
            check_values(&what, k, &plan, &m);
        }
    }
    assert_eq!(seen.len(), 2, "both forms ran: {seen:?}");
}

/// Under the descriptor profiles every word of `out` is each kernel's on the interpreter. Where
/// the kernel's lockstep order puts a barrier between its stores (`lower::simd::lockstep`) no store
/// joins another, and every store is a word store (`sst_split`'s first word moved to both ways of
/// its branch all the same); on the others the four are one 16-byte store, as under the identity
/// domains.
#[test]
fn a_store_a_barrier_orders_joins_no_other() {
    let Some(bc) = assemble_file(FIXTURE) else {
        return;
    };
    let mut ordered = 0;
    for (what, p) in profiles() {
        for k in KERNELS {
            let what = format!("{what} {k}");
            check_l3(&bc, k, &p, &what);
            let (plan, m) = typed_module(&bc, k, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let barriers = m
                .blocks()
                .iter()
                .flat_map(|b| &b.insts)
                .any(|n| matches!(n.inst, Inst::ControlBarrier { .. }));
            let (wide, views) = match barriers {
                true => (0, 1),
                false => (1, 2),
            };
            ordered += usize::from(barriers);
            assert_eq!(
                stores(&m),
                (wide, word_stores(k)),
                "{what}: (vector, word) stores"
            );
            assert_eq!(views_of(&m, 1), views, "{what}: views of out");
            check_values(&what, k, &plan, &m);
        }
    }
    assert!(ordered > 0, "a profile orders the kernels' lanes");
}
