//! Thread pointers held in a thread's array of structs at indices only the run knows, among the
//! structs' data, end to end.
//!
//! The owned fixture `engine/pooled_cells` holds a renderer's closure array: `closure_alloc` hands
//! out the next element or null, and `closure_alloc_extra` hands out a thread pointer to room at
//! the array's end, which the element keeps. The array's slots are not disciplined (its pointers
//! and its data meet at offsets the run picks), so it forwards as a pool
//! (`memory::provenance::cells`): a pointer loaded from it is any pointer that leaks, or null.
//!
//! - `pooled_closures` and `pooled_bytes` (a pointer into another array copied into the pool as
//!   bytes) compile and pass L3 on every committed profile, reading their pointers through cell
//!   loads, and on the CPU interpreter write what the M3 Max writes (`pooled_cells.m`, macOS
//!   27.0.1).
//! - `pooled_spill` (the pointer's bits stored into device memory and read back into the pool)
//!   writes what the M3 Max writes too: the bits are the pointer's offset in the thread's own
//!   memory, and the artifact carries `PrecisionNote::ThreadPointerBits`.
//! - `thread_bits_moved` (fixture `engine/thread_pointer_bits`: the bits computed on before they
//!   come back, their distances, their alignment and null's) does as well; `thread_bits_wild`, a
//!   pointer made of any integer, reaches no memory but the thread's own.
//! - `pb_alike`, `pb_table` and `pb_union` (fixture `shader_programs/pointer_bytes`: the bytes of
//!   pointers kept in thread memory, compared with one another's) write the words the conformance
//!   case `fixture-pointer-bytes` records of Metal.
//! - `pooled_context` (the same closures beside a context struct holding a constant pointer to an
//!   argument buffer of textures) compiles and passes L3 on the profiles of
//!   `generic_pointers`' tests; the runtime lane runs it against Metal's words.

use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{
    compile, engine_dir, interp_buffer, link_and_validate, llvm_assemble, profile, typed_module,
};
use crate::spirv::interp::{run, Config, Resources};
use crate::spirv::testing::committed_profiles;
use std::collections::BTreeMap;

/// The threads, all in one threadgroup.
pub(super) const THREADS: usize = 8;
/// The words each thread writes.
const WORDS: usize = 8;

/// What the M3 Max answers for `pooled_closures`, eight words a thread (the fixture's header).
#[rustfmt::skip]
const CLOSURES: [[f32; WORDS]; THREADS] = [
    [10.5, -1.0, -1.0, 1.0, 0.0, 1.0, 0.5, 1.0],
    [11.5, 2.5, -1.0, 2.0, 0.0, 3.0, 1.5, 1.0],
    [12.5, 23.5, -1.0, 2.0, 0.0, 3.0, 5.0, 2.0],
    [13.5, 24.5, 5.5, 3.0, 0.0, 6.0, 7.0, 2.0],
    [14.5, -1.0, -1.0, 1.0, 0.0, 1.0, 4.5, 1.0],
    [15.5, 6.5, -1.0, 2.0, 0.0, 3.0, 5.5, 1.0],
    [16.5, 27.5, -1.0, 2.0, 0.0, 3.0, 13.0, 2.0],
    [17.5, 28.5, 9.5, 3.0, 0.0, 6.0, 15.0, 2.0],
];

/// What the M3 Max answers for `pooled_bytes` and `pooled_spill` alike.
#[rustfmt::skip]
const COPIED: [[f32; WORDS]; THREADS] = [
    [0.5, 100.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [2.5, 102.5, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
    [4.5, 104.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [6.5, 106.5, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
    [4.5, 104.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [6.5, 106.5, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
    [8.5, 108.5, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [10.5, 110.5, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
];

fn fixture() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("pooled_cells.ll"))
}

fn bits_fixture() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("thread_pointer_bits.ll"))
}

/// The kernels' output, zeros, and `in[i] = i + 0.5`.
fn out_and_in() -> [Vec<u8>; 2] {
    let halves = (0..16u16).flat_map(|i| (f32::from(i) + 0.5).to_le_bytes());
    [vec![0; 4 * WORDS * THREADS], halves.collect()]
}

/// Kernel `entry` on every committed profile: compiled, past L3, its plan's `census` strategy taken
/// where one is named, and run on the CPU interpreter, eight threads in one threadgroup, over
/// `buffers` at 0 up: each profile's buffers after the run, and whether its artifact carries
/// `ThreadPointerBits`. The interpreter refuses an access outside a variable.
pub(super) fn answers(
    bc: &[u8],
    (entry, census): (&str, Option<&str>),
    buffers: &[Vec<u8>],
) -> Vec<(String, Vec<Vec<u8>>, bool)> {
    let mut all = Vec::new();
    for (stem, p) in committed_profiles().expect("profiles") {
        let a = compile(bc, entry, &p).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {entry}: L3: {e}"));
        let (plan, m) = typed_module(bc, entry, &p).expect("module");
        let taken = |c| plan.census().get(c).is_some_and(|(n, _)| *n > 0);
        assert!(
            census.is_none_or(taken),
            "{stem} {entry}: {:?}",
            plan.census()
        );
        for f in &plan.push.fields {
            match (f.field, f.loc) {
                (
                    PushField::SlotBindOffset(_) | PushField::DispatchRegion,
                    PushLoc::Push { .. },
                ) => {}
                (field, _) if super::identity_harness::fills(field) => {}
                other => panic!("{stem} {entry}: unexpected push field {other:?}"),
            }
        }
        let res = Resources {
            buffers: (0..)
                .zip(buffers)
                .map(|(slot, b)| interp_buffer(slot, b.clone()))
                .collect(),
            push: vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)],
            spec: BTreeMap::from(crate::pipeline::threadgroup_constants([
                THREADS as u32,
                1,
                1,
            ])),
        };
        let res = super::identity_harness::bind_plan(&plan, res, &BTreeMap::new());
        let cfg = Config {
            workgroups: [1, 1, 1],
            ..Config::default()
        };
        let out = run(&m, &cfg, res).unwrap_or_else(|e| panic!("{stem} {entry}: {e:?}"));
        let noted = a.precision.contains(&PrecisionNote::ThreadPointerBits);
        all.push((stem, out.buffers, noted));
    }
    all
}

/// Buffer `bytes` as rows of words, one a thread.
fn rows(bytes: &[u8]) -> Vec<Vec<f32>> {
    let words = bytes.as_chunks::<4>().0.iter();
    let words: Vec<f32> = words.map(|w| f32::from_le_bytes(*w)).collect();
    words.chunks(WORDS).map(<[f32]>::to_vec).collect()
}

/// [`answers`], its words checked against `metal`, and `ThreadPointerBits` against `noted`.
fn answers_as_metal(
    bc: &[u8],
    (entry, census): (&str, &str),
    more: &[Vec<u8>],
    metal: &[[f32; WORDS]],
    noted: bool,
) {
    let buffers: Vec<Vec<u8>> = out_and_in()
        .into_iter()
        .chain(more.iter().cloned())
        .collect();
    for (stem, buffers, has) in answers(bc, (entry, Some(census)), &buffers) {
        for (t, (got, want)) in rows(&buffers[0]).iter().zip(metal).enumerate() {
            assert_eq!(got, want, "{stem} {entry}: thread {t}");
        }
        assert_eq!(has, noted, "{stem} {entry}: ThreadPointerBits");
    }
}

/// Elements handed out at run-time indices, each holding a thread pointer to room at the array's
/// end, read back through the pool as Metal reads them.
#[test]
fn pointers_a_closure_array_holds_answer_as_metal() {
    let bc = fixture();
    let kernel = ("pooled_closures", "access.cell.load");
    answers_as_metal(&bc, kernel, &[], &CLOSURES, false);
}

/// A pointer into another array copied into the pool as data is read back and written through as
/// Metal's is: as bytes, and as an integer of its bits that passed through device memory.
#[test]
fn a_pointer_copied_into_a_pool_as_data_answers_as_metal() {
    let bc = fixture();
    let len = 8u32.to_le_bytes().to_vec();
    let kernel = ("pooled_bytes", "access.cell.load");
    answers_as_metal(&bc, kernel, &[len], &COPIED, false);
    let spill = vec![0; 8 * THREADS];
    let kernel = ("pooled_spill", "access.cell.load");
    answers_as_metal(&bc, kernel, &[spill], &COPIED, true);
}

/// The bits of a thread pointer computed on as an integer: a distance, an alignment, a null and a
/// neighbour's address are what the fixture's header states of Metal.
#[test]
fn a_thread_pointer_s_bits_come_back_as_the_pointer() {
    let spill = vec![0; 32 * THREADS];
    let metal: Vec<[f32; WORDS]> = (0..THREADS as u16)
        .map(|t| {
            let val = |k: u16| f32::from(t + k) + 0.5;
            let n = t & 1;
            let last = val(2) + if n == 1 { 100.0 } else { 0.0 };
            let (null, last) = if t < 4 { (1.0, -1.0) } else { (0.0, last) };
            let next = val(n + 1);
            [next, next + 100.0, 1.0, 12.0, 1.0, null, last, val(n)]
        })
        .collect();
    let kernel = ("thread_bits_moved", "access.private.inttoptr");
    answers_as_metal(&bits_fixture(), kernel, &[spill], &metal, true);
}

/// A thread pointer made of an integer that is no thread pointer's bits, which Metal leaves
/// undefined, reads and writes the thread's own memory alone: no access leaves the arena (the
/// interpreter would refuse it), one past its end reads 0 and stores nothing, one of null's word
/// touches no variable, and no device buffer changes but at the kernel's own stores.
#[test]
fn a_thread_pointer_of_any_integer_stays_in_the_thread_s_memory() {
    let wild: [u64; THREADS] = [
        0,
        1,
        3,
        0xffff_fffc,
        0xffff_ffff,
        1 << 32,
        0xdead_beef_0000_0000,
        u64::MAX,
    ];
    let spill = vec![0xab_u8; 32 * THREADS];
    let wilds: Vec<u8> = wild.iter().flat_map(|w| w.to_le_bytes()).collect();
    let [out, input] = out_and_in();
    let buffers = [out, input, spill.clone(), wilds.clone()];
    let kernel = ("thread_bits_wild", Some("access.private.inttoptr"));
    for (stem, buffers, _) in answers(&bits_fixture(), kernel, &buffers) {
        assert_eq!(buffers[3], wilds, "{stem}");
        for (t, (got, was)) in buffers[2].chunks(32).zip(spill.chunks(32)).enumerate() {
            assert_eq!(got[8..], was[8..], "{stem}: thread {t}'s spill");
        }
        for (t, got) in rows(&buffers[0]).iter().enumerate() {
            let low = wild[t] as u32;
            if low >= 0xffff_0000 {
                assert_eq!(got[0], 0.0, "{stem}: thread {t}");
            }
            if low == 0 || low >= 0xffff_0000 {
                let vals: Vec<f32> = (0..4u16).map(|k| f32::from(t as u16 + k) + 0.5).collect();
                assert_eq!(got[1..5], vals, "{stem}: thread {t}");
            }
        }
    }
}

/// The closures beside a context struct holding a constant pointer to an argument buffer of
/// textures compile and pass L3.
#[test]
fn a_context_s_argument_buffer_beside_a_pool_compiles() {
    let bc = fixture();
    for stem in ["lavapipe", "amd-780m-radv", "moltenvk-m3"] {
        let p = profile(stem).expect("profile");
        let a = compile(&bc, "pooled_context", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
    }
}

/// The bytes of a pointer kept in thread memory are its address's, whatever its slot held before:
/// two slots of one address have the same bytes, in a struct copied from an array's element, in a
/// table and in a union of the pointer and an integer.
#[test]
fn the_bytes_of_a_pointer_in_thread_memory_are_its_address_s() {
    const PICK: [[u32; 2]; THREADS] = [
        [0, 0],
        [0, 3],
        [1, 4],
        [0, 1],
        [1, 3],
        [0, 2],
        [2, 1],
        [2, 2],
    ];
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/pointer_bytes.ll"));
    let bytes = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let pick = bytes(PICK.as_flattened());
    let out = vec![0xff; 8 * THREADS];
    let input = bytes(&[13, 17, 19, 23]);
    // The five pointers are the input's, one of the thread's own words' and null, then the first
    // two again.
    let kept = |t: u32, k: u32| [13, t + 7, 99][(k % 3) as usize];
    let union_at = |t: u32, k: u32| if k % 3 < 2 { t & 3 } else { 1 };
    let words = |row: &dyn Fn(u32, [u32; 2]) -> [u32; 2]| -> Vec<u8> {
        let rows = (0u32..).zip(PICK).flat_map(|(t, p)| row(t, p));
        bytes(&rows.collect::<Vec<u32>>())
    };
    let same = |a: u32, b: u32| u32::from(a % 3 == b % 3);
    let kernels = [
        (
            "pb_alike",
            vec![out.clone(), input.clone(), pick.clone()],
            words(&|t, [a, b]| [same(a, b), kept(t, a) + 100 * b]),
        ),
        (
            "pb_table",
            vec![out.clone(), input.clone(), pick.clone()],
            words(&|t, [a, b]| [same(a, b), kept(t, a)]),
        ),
        (
            "pb_union",
            vec![out, input, pick],
            words(&|t, [a, b]| {
                let same = union_at(t, a) == union_at(t, b);
                [u32::from(same), t + 7 * union_at(t, t)]
            }),
        ),
    ];
    for (entry, buffers, metal) in kernels {
        for (stem, buffers, _) in answers(&bc, (entry, None), &buffers) {
            assert_eq!(buffers[0], metal, "{stem} {entry}");
        }
    }
}
