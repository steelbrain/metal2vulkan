//! Indirect command buffers of dispatches a kernel encodes, under the identity domains
//! (`lower::access::icb`): run on the CPU interpreter, the owned fixtures' kernels write in a
//! command's record what an encoding by the CPU writes there (`IndirectDispatchLayout`), state what
//! no record holds as facts, and write nothing past the capacity.

use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::testing::{compile, engine_fixture, link_and_validate, profile, typed_module};
use crate::pipeline::{
    nonuniform_region_bytes, region_bytes, IndirectDispatchLayout, GRID_TILE_THREADS,
};
use crate::spirv::interp::{run, Config};

use super::engine_identity_icb::{guest, thread_resources, NIL, RECORDS};
use super::engine_word_phases::slot_word;

const PROFILES: [&str; 3] = ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"];

/// The records of three commands of two slots each, every byte of a command 0xAB.
fn records() -> (IndirectDispatchLayout, Vec<u8>) {
    let layout = IndirectDispatchLayout::new(2).expect("a layout");
    let mut records = vec![0xABu8; layout.bytes(3) as usize];
    let header = layout.header(3, NIL);
    records[..header.len()].copy_from_slice(&header);
    (layout, records)
}

/// The records after thread 0 of kernel `entry` of `fixture`, whose buffer 0 is `encoder` and whose
/// others are `slots`, ran over `records`, on profile `stem`; with the kernel's facts.
fn encoded(
    (fixture, entry): (&str, &str),
    stem: &str,
    (encoder, slots): (&[u64], &[Vec<u8>]),
    records: &[u8],
) -> (Vec<u8>, Vec<RuntimeFact>) {
    let bc = engine_fixture(fixture);
    let p = profile(stem).unwrap_or_else(|e| panic!("{e}"));
    let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e:?}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: {e}"));
    let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
    let word = encoder.iter().flat_map(|w| w.to_le_bytes()).collect();
    let slots: Vec<Option<Vec<u8>>> = std::iter::once(Some(word))
        .chain(slots.iter().cloned().map(Some))
        .collect();
    let resources = thread_resources(&plan, &slots, records);
    let out = run(&m, &Config::default(), resources).unwrap_or_else(|e| panic!("{stem}: {e}"));
    (out.buffers[slots.len()].clone(), plan.facts.to_vec())
}

/// `words`, in bytes.
fn bytes(words: &[u32]) -> Vec<u8> {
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
