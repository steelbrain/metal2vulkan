//! Indirect command buffers of dispatches a kernel encodes, under the identity domains
//! (`lower::access::icb`): run on the CPU interpreter, the owned fixtures' kernels write in a
//! command's record what an encoding by the CPU writes there (`IndirectDispatchLayout`), state what
//! no record holds as facts, and write nothing past the capacity.

use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::testing::{
    compile, engine_fixture, fixtures_dir, link_and_validate, llvm_assemble, profile, typed_module,
};
use crate::pipeline::{
    nonuniform_region_bytes, region_bytes, IndirectDispatchLayout, GRID_TILE_THREADS,
};
use crate::spirv::interp::{run, Config};

use super::engine_identity_icb::{guest, thread_resources, NIL, RECORDS};
use super::engine_word_phases::slot_word;

const PROFILES: [&str; 3] = ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"];

/// The records of three commands of two slots each, every byte of a command 0xAB.
pub(super) fn records() -> (IndirectDispatchLayout, Vec<u8>) {
    let layout = IndirectDispatchLayout::new(2).expect("a layout");
    let mut records = vec![0xABu8; layout.bytes(3) as usize];
    let header = layout.header(3, NIL);
    records[..header.len()].copy_from_slice(&header);
    (layout, records)
}

/// The records after thread 0 of kernel `entry` of `fixture`, whose buffer 0 is `encoder` and whose
/// others are `slots`, ran over `records`, on profile `stem`; with the kernel's facts.
pub(super) fn encoded(
    (fixture, entry): (&str, &str),
    stem: &str,
    (encoder, slots): (&[u64], &[Vec<u8>]),
    records: &[u8],
) -> (Vec<u8>, Vec<RuntimeFact>) {
    encoded_by(
        (&engine_fixture(fixture), entry),
        stem,
        (encoder, slots),
        records,
    )
}

/// [`encoded`], of kernel `entry` of the bitcode `bc`.
pub(super) fn encoded_by(
    (bc, entry): (&[u8], &str),
    stem: &str,
    (encoder, slots): (&[u64], &[Vec<u8>]),
    records: &[u8],
) -> (Vec<u8>, Vec<RuntimeFact>) {
    let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
    let a = compile(bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
    let (plan, m) = typed_module(bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
    let word = encoder.iter().flat_map(|w| w.to_le_bytes()).collect();
    let slots: Vec<Option<Vec<u8>>> = std::iter::once(Some(word))
        .chain(slots.iter().cloned().map(Some))
        .collect();
    let resources = thread_resources(&plan, &slots, records);
    let out = run(&m, &Config::default(), resources).unwrap_or_else(|e| panic!("{stem}: {e}"));
    (out.buffers[slots.len()].clone(), plan.facts.to_vec())
}

/// `words`, in bytes.
pub(super) fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The three `u32`s at `at` of `record`.
fn three(record: &[u8], at: u32) -> [u32; 3] {
    let at = at as usize;
    std::array::from_fn(|i| {
        u32::from_le_bytes(record[at + 4 * i..][..4].try_into().expect("a word"))
    })
}

/// A dispatch in threads and in threadgroups of 8 by 4: the record's threadgroups and their region
/// are the ones an encoding by the CPU writes, and its tiles, each of `GRID_TILE_THREADS` threads,
/// cover the grid. An empty grid dispatches nothing in either form. The rest of the records stay.
/// The size, the threadgroup memory and the barrier are facts.
#[test]
fn a_kernels_dispatch_writes_both_forms_of_the_record() {
    let size = [8, 4, 1];
    let grids: [([u32; 3], bool); 9] = [
        ([64, 32, 1], true),
        ([13, 5, 1], true),
        ([1, 1, 1], true),
        ([1000, 3, 7], true),
        ([1, 700, 1], true),
        ([0, 5, 1], true),
        ([3, 2, 1], false),
        ([1, 1, 90], false),
        ([4, 0, 1], false),
    ];
    for stem in PROFILES {
        for (grid, in_threads) in grids {
            let (layout, before) = records();
            let [x, y, z] = grid;
            let slots = [
                bytes(&[x, y, z, u32::from(!in_threads)]),
                vec![0; 16],
                vec![0; 16],
            ];
            let name = "icb_replay_encode_dispatch";
            let (after, facts) = encoded((name, name), stem, (&[RECORDS], &slots), &before);
            let what = format!("{stem}: {grid:?}, in threads: {in_threads}");
            let threads: [u32; 3] = match in_threads {
                true => grid,
                false => std::array::from_fn(|axis| grid[axis] * size[axis]),
            };
            let groups: [u32; 3] = std::array::from_fn(|axis| threads[axis].div_ceil(size[axis]));
            let ragged = (0..3).any(|axis| !threads[axis].is_multiple_of(size[axis]));
            let at = layout.command(0) as usize;
            let record = &after[at..at + layout.stride() as usize];
            let none = grid.contains(&0);
            let want = if none { [0; 3] } else { groups };
            assert_eq!(three(record, layout.counts(false)), want, "{what}");
            let region = |tiles| &record[layout.region(tiles) as usize..][..32];
            let of = |nominal, partly| match partly {
                true => nonuniform_region_bytes([0; 3], threads, nominal),
                false => region_bytes([0; 3], threads, nominal),
            };
            let tiles = three(record, layout.counts(true));
            if none {
                assert_eq!(tiles, [0; 3], "{what}");
            } else {
                assert_eq!(region(false), of(size, ragged).expect("a region"), "{what}");
                let nominal = three(record, layout.region(true) + 12)[0];
                let tile: [u32; 3] =
                    std::array::from_fn(|axis| 1 + (nominal >> (10 * axis) & 0x3FF));
                assert_eq!(tile.iter().product::<u32>(), GRID_TILE_THREADS, "{what}");
                let cover: [u32; 3] =
                    std::array::from_fn(|axis| threads[axis].div_ceil(tile[axis]));
                assert_eq!(tiles, cover, "{what}: {tile:?}");
                let partly = (0..3).any(|axis| !threads[axis].is_multiple_of(tile[axis]));
                assert_eq!(region(true), of(tile, partly).expect("a region"), "{what}");
            }
            for tiles in [true, false] {
                let state = &record[layout.state(tiles) as usize..][..4];
                assert_eq!(state, [0xAB; 4], "{what}: the pipeline state's word");
            }
            // Its slot words, its stage-in region and every other command stay.
            let mut same = before.clone();
            let changed = at + layout.counts(true) as usize..at + layout.stage_in_region() as usize;
            same[changed.clone()].copy_from_slice(&after[changed]);
            assert!(same == after, "{what}: a byte outside the dispatch changed");
            let stated = [
                RuntimeFact::EncodedDispatch {
                    size: Some(size),
                    threads: false,
                },
                RuntimeFact::EncodedDispatch {
                    size: Some(size),
                    threads: true,
                },
                RuntimeFact::EncodedThreadgroupMemory {
                    index: Some(0),
                    length: Some(128),
                },
                RuntimeFact::EncodedBarrier,
            ];
            for fact in stated {
                assert!(facts.contains(&fact), "{what}: {fact:?} of {facts:?}");
            }
        }
    }
}

/// A dispatch of a size the kernel reads from memory: its record holds that size, and the fact
/// names none; a size of 0 or past 1024 on an axis dispatches nothing. Its stage-in region is the
/// one it is given.
#[test]
fn a_kernels_dispatch_of_a_read_size_holds_it_and_names_none() {
    let name = "icb_stage_in_encode";
    for stem in PROFILES {
        for (size, groups) in [(16, 3), (1024, 1), (0, 0), (1025, 0)] {
            let (layout, before) = records();
            let slots = [
                bytes(&[1, 2, 3, 40]),
                bytes(&[4, 5, 6, size]),
                vec![0; 16],
                vec![0; 16],
            ];
            let (after, facts) = encoded((name, name), stem, (&[RECORDS], &slots), &before);
            let record = &after[layout.command(0) as usize..][..layout.stride() as usize];
            let what = format!("{stem}: a side of {size}");
            let counts = three(record, layout.counts(false));
            if groups == 0 {
                assert_eq!(counts, [0; 3], "{what}");
                assert_eq!(three(record, layout.counts(true)), [0; 3], "{what}");
            } else {
                assert_eq!(counts, [groups, 1, 1], "{what}");
                let nominal = three(record, layout.region(false) + 12)[0];
                assert_eq!(nominal, size - 1, "{what}");
            }
            let region = &record[layout.stage_in_region() as usize..][..24];
            assert_eq!(region, bytes(&[1, 2, 3, 4, 5, 6]), "{what}");
            let read = RuntimeFact::EncodedDispatch {
                size: None,
                threads: true,
            };
            assert!(facts.contains(&read), "{what}: {facts:?}");
            assert!(!facts.contains(&RuntimeFact::EncodedBarrier), "{what}");
        }
    }
}

/// A kernel's copy of a command, within one buffer: command 0 takes every byte of command 2, and no
/// other byte changes; a copy from or to a command past the capacity, or of a command buffer whose
/// word is 0 on either side, writes nothing. The kernel states that it copies.
#[test]
fn a_kernels_copy_of_a_dispatch_writes_the_whole_command_alone() {
    let layout = IndirectDispatchLayout::new(2).expect("a layout");
    let mut records: Vec<u8> = (0..layout.bytes(3)).map(|i| (i % 251) as u8).collect();
    let header = layout.header(3, NIL);
    records[..header.len()].copy_from_slice(&header);
    let command = |i: u32| {
        let at = layout.command(i) as usize;
        at..at + layout.stride() as usize
    };
    let mut copied = records.clone();
    copied.copy_within(command(2), command(0).start);
    assert_ne!(copied, records);
    for stem in PROFILES {
        for (into, from, [to, of], after) in [
            (RECORDS, RECORDS, [0u32, 2], &copied),
            (RECORDS, RECORDS, [3, 2], &records),
            (RECORDS, RECORDS, [0, 3], &records),
            (0, RECORDS, [0, 2], &records),
            (RECORDS, 0, [0, 2], &records),
        ] {
            let (held, facts) = encoded(
                ("icb_command_copies", "icb_copies_compute"),
                stem,
                (&[into, from], &[bytes(&[to, of])]),
                &records,
            );
            let what = format!("{stem}: {of} of {from:#x} over {to} of {into:#x}");
            assert!(held == *after, "{what}");
            assert!(facts.contains(&RuntimeFact::DispatchCopies), "{what}");
        }
    }
}

/// The same between two buffers of other counts of slots: the dispatch is copied, and the words of
/// the slots both commands hold.
#[test]
fn a_kernels_copy_between_dispatches_of_other_slots_copies_the_dispatch() {
    for (into_slots, from_slots) in [(0, 2), (2, 0), (1, 3), (3, 1)] {
        let of = |slots, first: u32| {
            let layout = IndirectDispatchLayout::new(slots).expect("a layout");
            let mut records: Vec<u8> = (0..layout.bytes(2) as u32)
                .map(|i| ((i + first) % 251) as u8)
                .collect();
            let header = layout.header(2, NIL);
            records[..header.len()].copy_from_slice(&header);
            (layout, records)
        };
        let ((into, mut both), (from, held)) = (of(into_slots, 0), of(from_slots, 100));
        both.resize(both.len().next_multiple_of(16), 0);
        let second = both.len();
        both.extend_from_slice(&held);
        let mut after = both.clone();
        let (to, source) = (into.command(1) as usize, second + from.command(0) as usize);
        let shared = 8 * into_slots.min(from_slots) as usize;
        after.copy_within(source..source + shared, to);
        let tail = source + 8 * from_slots as usize..source + from.stride() as usize;
        after.copy_within(tail, to + 8 * into_slots as usize);
        assert_ne!(after, both);
        for stem in PROFILES {
            let (words, _) = encoded(
                ("icb_command_copies", "icb_copies_compute"),
                stem,
                (&[RECORDS, RECORDS + second as u64], &[bytes(&[1, 0])]),
                &both,
            );
            assert!(
                words == after,
                "{stem}: {from_slots} slots over {into_slots}"
            );
        }
    }
}

/// A threadgroup memory length a kernel sets lies at its index, of a constant or one it reads, where
/// the buffer's commands hold one there, and changes nothing elsewhere; a reset makes every length 0,
/// and a copy takes the ones both commands hold.
#[test]
fn a_kernels_threadgroup_memory_lengths_lie_at_their_indices() {
    let held = |indices| {
        let layout = (IndirectDispatchLayout::new(1).expect("a layout")).with_lengths(indices);
        let mut records = vec![0xABu8; layout.bytes(8) as usize];
        let header = layout.header(8, NIL);
        records[..header.len()].copy_from_slice(&header);
        (layout, records)
    };
    let fixture = llvm_assemble(&fixtures_dir().join("shader_programs/read_dispatches.ll"));
    for stem in PROFILES {
        for indices in [0, 1, 2, 5] {
            let (layout, before) = held(indices);
            // A length and its index, and the threadgroups: command 0 has one at index 0, command 1
            // one at index 1.
            let plans = bytes(&[[48, 0, 0, 2], [1000, 1, 0, 1]].concat());
            let slots = [plans, vec![0; 16], bytes(&[2])];
            let encoder = [RECORDS, 7, 9];
            let entry = (&fixture[..], "rdd_encode_memory");
            let (after, facts) = encoded_by(entry, stem, (&encoder, &slots), &before);
            for (at, own) in [(0, [48, 0]), (1, [0, 1000])] {
                let command = &after[layout.command(at) as usize..][..layout.stride() as usize];
                let words: Vec<u32> = (0..indices)
                    .map(|index| three(&[command, &[0u8; 8][..]].concat(), layout.length(index))[0])
                    .collect();
                let mut want = own.to_vec();
                want.resize(indices as usize, 0);
                assert_eq!(words, want, "{stem}: command {at} of {indices} lengths");
                let state = three(command, layout.state(false) - 8)[2];
                assert_eq!(state, [7, 9][at as usize], "{stem}: its state");
            }
            let rest = layout.command(2) as usize;
            assert!(after[rest..] == before[rest..], "{stem}: another command");
            let read = RuntimeFact::EncodedThreadgroupMemory {
                index: None,
                length: None,
            };
            assert!(facts.contains(&read), "{stem}: {facts:?}");
        }
        for (to, from) in [(1, 4), (4, 1), (3, 3), (0, 2)] {
            let ((into, mut both), (source, second)) = (held(to), held(from));
            both.resize(both.len().next_multiple_of(16), 0);
            let at = both.len();
            both.extend_from_slice(&second);
            let first = at + source.command(0) as usize + source.length(0) as usize;
            for index in 0..from as usize {
                both[first + 4 * index..][..4].copy_from_slice(&(16 + index as u32).to_le_bytes());
            }
            let copy = (
                &engine_fixture("icb_command_copies")[..],
                "icb_copies_compute",
            );
            let slots = [bytes(&[1, 0])];
            let encoder = [RECORDS, RECORDS + at as u64];
            let (after, _) = encoded_by(copy, stem, (&encoder, &slots), &both);
            let command = into.command(1) as usize;
            for index in 0..to.min(from) {
                let length = &after[command + into.length(index) as usize..][..4];
                let what = format!("{stem}: length {index} of {from} over {to}");
                assert_eq!(length, (16 + index).to_le_bytes(), "{what}");
            }
            let next = into.command(2) as usize;
            assert!(
                after[next..] == both[next..],
                "{stem}: past the command, {from} over {to}"
            );
        }
    }
}

/// Two kernel buffers a kernel binds of a command: their addresses, less the bias every slot word
/// has, at their slots, and nothing else.
#[test]
fn a_kernels_buffers_of_a_dispatch_lie_at_their_slots() {
    let name = "icb_replay_encode_buffers";
    for stem in PROFILES {
        let (layout, before) = records();
        let slots = [vec![0; 256], vec![0; 256]];
        let (after, facts) = encoded((name, name), stem, (&[RECORDS], &slots), &before);
        let mut want = before.clone();
        let at = layout.command(0) as usize;
        for slot in 0..2 {
            let word = slot_word(guest(1 + slot)).to_le_bytes();
            want[at + layout.slot(slot as u32) as usize..][..8].copy_from_slice(&word);
        }
        assert!(after == want, "{stem}");
        let states = facts.iter().any(|fact| fact.name().starts_with("Encoded"));
        assert!(!states, "{stem}: {facts:?}");
    }
}

/// A kernel's reset of a dispatch: no workgroup in either form and a stage-in region of zeros, its
/// slot words as they were and no other command changed; through a nil command buffer, nothing.
#[test]
fn a_kernels_reset_of_a_dispatch_leaves_it_nothing_to_run() {
    let name = "icb_reset_encode";
    for stem in PROFILES {
        let (layout, before) = records();
        let slots = [vec![0; 16], vec![0; 16]];
        let (after, _) = encoded((name, name), stem, (&[RECORDS, 0], &slots), &before);
        let mut want = before.clone();
        let at = layout.command(1) as usize;
        for (from, len) in [(layout.counts(true), 32), (layout.stage_in_region(), 24)] {
            want[at + from as usize..][..len].fill(0);
        }
        assert!(after == want, "{stem}");
        let (after, _) = encoded((name, name), stem, (&[0, 0], &slots), &before);
        assert!(after == before, "{stem}: a nil command buffer");
    }
}
