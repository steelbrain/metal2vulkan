//! Mesh draws a function encodes into an indirect command buffer, under the identity domains
//! (`lower::access::icb`): run on the CPU interpreter, the owned fixtures' kernels write in a
//! command's record what an encoding by the CPU writes there (`IndirectMeshLayout`), state what no
//! record holds as facts, and write nothing of a buffer of other commands.

use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::{
    nonuniform_region_bytes, region_bytes, IndirectDispatchLayout, IndirectDrawLayout,
    IndirectMeshLayout, Stage,
};

use super::engine_identity_dispatches::{bytes, encoded};
use super::engine_identity_icb::{guest, NIL, RECORDS};
use super::engine_word_phases::slot_word;

const PROFILES: [&str; 3] = ["lavapipe", "moltenvk-m3", "amd-780m-hawkpoint-radv"];

/// The records of three commands holding `slots` slots, every byte of a command 0xAB.
fn records(slots: [u32; 3]) -> (IndirectMeshLayout, Vec<u8>) {
    let layout = IndirectMeshLayout::new(slots).expect("a layout");
    let mut records = vec![0xABu8; layout.bytes(3) as usize];
    let header = layout.header(3, NIL);
    records[..header.len()].copy_from_slice(&header);
    (layout, records)
}

/// A draw's grid, in threads or not, and its threads per object and per mesh threadgroup.
type Draw = ([u32; 3], bool, [[u32; 3]; 2]);

/// What a command holds of `draw`: its regions, none for a size no region holds, and its counts.
fn drawn((grid, threads, [object, mesh]): Draw) -> ([Option<[u8; 32]>; 2], Vec<u8>) {
    let by = |size: [u32; 3], up: bool| -> [u32; 3] {
        std::array::from_fn(|axis| match (threads, size[axis].max(1)) {
            (false, _) => grid[axis],
            (true, side) if up => grid[axis].div_ceil(side),
            (true, side) => grid[axis] / side,
        })
    };
    let ragged = threads && (0..3).any(|axis| !grid[axis].is_multiple_of(object[axis].max(1)));
    let of = if threads { grid } else { [0; 3] };
    let regions = [
        match ragged {
            true => nonuniform_region_bytes([0; 3], of, object),
            false => region_bytes([0; 3], of, object),
        },
        region_bytes([0; 3], [0; 3], mesh),
    ];
    let runs = |held: bool, counts| if held { counts } else { [0; 3] };
    let mesh_held = regions[1].is_some();
    let counts = IndirectMeshLayout::count_bytes(
        runs(mesh_held && regions[0].is_some(), by(object, true)),
        runs(mesh_held, by(mesh, false)),
    );
    (regions, counts.to_vec())
}

/// Checks that `after` is `before` with command `command` holding `draw`, whatever its regions hold
/// of a size none does, and takes the regions it holds into `before`.
fn check(
    (layout, command): (IndirectMeshLayout, u32),
    (before, after): (&mut [u8], &[u8]),
    draw: Draw,
    what: &str,
) {
    let (regions, counts) = drawn(draw);
    let at = layout.command(command) as usize;
    for (region, place) in regions.into_iter().zip([at, at + 32]) {
        let held = region.unwrap_or_else(|| after[place..][..32].try_into().expect("a region"));
        before[place..][..32].copy_from_slice(&held);
    }
    before[at + layout.counts() as usize..][..counts.len()].copy_from_slice(&counts);
    assert!(before == after, "{what}: {draw:?}");
}

/// Kernels' draws of threadgroups and of threads, each size a constant: the record holds what an
/// encoding by the CPU writes and nothing else changes; the sizes are facts. A reset leaves counts
/// of 0, and its slots' words.
#[test]
fn a_kernels_mesh_draws_write_their_records() {
    let groups: Draw = ([3, 2, 1], false, [[1; 3], [4, 1, 1]]);
    let threads: Draw = ([12, 4, 1], true, [[1; 3], [4, 2, 1]]);
    for stem in PROFILES {
        for (entry, draw) in [("icb_enc_groups", groups), ("icb_enc_threads", threads)] {
            let (layout, mut before) = records([0, 1, 0]);
            let name = ("icb_mesh_encode", entry);
            let (after, facts) = encoded(name, stem, (&[RECORDS], &[vec![0; 16]]), &before);
            if draw.1 {
                let at = layout.command(0) as usize + layout.slot(1, 0) as usize;
                before[at..at + 8].copy_from_slice(&slot_word(guest(1)).to_le_bytes());
            }
            check((layout, 0), (&mut before, &after), draw, entry);
            for (stage, size) in [Stage::Object, Stage::Mesh].into_iter().zip(draw.2) {
                let size = Some(size);
                let fact = RuntimeFact::EncodedMeshThreadgroup { stage, size };
                assert!(facts.contains(&fact), "{stem}: {entry}: {fact:?}");
            }
        }
        let (layout, mut before) = records([0, 1, 0]);
        let name = ("icb_mesh_encode", "icb_enc_reset");
        let (after, _) = encoded(name, stem, (&[RECORDS], &[vec![0; 16]]), &before);
        // What a reset writes past the slots' words of a command of draws, and the second draw's
        // regions.
        let at = layout.command(1) as usize;
        let slots = at + layout.slot(1, 0) as usize + 8;
        let counts = at + layout.counts() as usize;
        let bytes = IndirectMeshLayout::COUNT_BYTES as usize;
        assert!(after[counts..counts + bytes].iter().all(|&byte| byte == 0));
        before[at..at + 64].copy_from_slice(&after[at..at + 64]);
        before[slots..counts + bytes].copy_from_slice(&after[slots..counts + bytes]);
        check((layout, 0), (&mut before, &after), groups, stem);
    }
}

/// A draw of sizes the kernel reads, with an object, a mesh and a fragment buffer: the record holds
/// it, and a size no region holds draws nothing in the forms that run it; each buffer's word is at
/// its slot, and one past its function's slots, or of a command past the capacity, is written
/// nowhere. The facts name no size and no length.
#[test]
fn a_kernels_mesh_draw_of_read_sizes_holds_them_with_its_buffers() {
    let draws: [Draw; 5] = [
        ([13, 5, 1], true, [[4, 2, 1], [2, 2, 1]]),
        ([64, 32, 2], true, [[1024, 1, 1], [1, 1, 1024]]),
        ([0, 5, 1], true, [[4, 2, 1], [2, 2, 1]]),
        ([8, 8, 1], true, [[0, 2, 1], [2, 2, 1]]),
        ([8, 8, 1], true, [[4, 2, 1], [1025, 1, 1]]),
    ];
    let name = ("icb_mesh_buffers", "icb_mesh_slots");
    for stem in PROFILES {
        for (draw, [command, object, mesh, fragment]) in
            (draws.into_iter()).flat_map(|draw| [(draw, [1u32, 0, 1, 2]), (draw, [2, 2, 2, 3])])
        {
            let (layout, mut before) = records([1, 2, 3]);
            let (grid, _, [of, by]) = draw;
            let words = [
                bytes(&[grid, of, by].map(|[x, y, z]| [x, y, z, 0]).concat()),
                bytes(&[command, object, mesh, fragment]),
                vec![0; 16],
                vec![0; 16],
                vec![0; 16],
            ];
            let (after, facts) = encoded(name, stem, (&[RECORDS], &words), &before);
            let what = format!("{stem}: command {command}");
            for (function, slot, count) in [(0, object, 1), (1, mesh, 2), (2, fragment, 3)] {
                if slot < count {
                    let at =
                        layout.command(command) as usize + layout.slot(function, slot) as usize;
                    let word = slot_word(guest(3 + function)).to_le_bytes();
                    before[at..at + 8].copy_from_slice(&word);
                }
            }
            check((layout, command), (&mut before, &after), draw, &what);
            for fact in [
                RuntimeFact::EncodedMeshThreadgroup {
                    stage: Stage::Object,
                    size: None,
                },
                RuntimeFact::EncodedMeshThreadgroup {
                    stage: Stage::Mesh,
                    size: None,
                },
                RuntimeFact::EncodedObjectMemory {
                    index: None,
                    length: None,
                },
            ] {
                assert!(facts.contains(&fact), "{what}: {fact:?} of {facts:?}");
            }
        }
        let (_, before) = records([1, 2, 3]);
        let words = [
            vec![1; 48],
            bytes(&[3, 0, 0, 0]),
            vec![0; 16],
            vec![0; 16],
            vec![0; 16],
        ];
        let (after, _) = encoded(name, stem, (&[RECORDS], &words), &before);
        assert!(after == before, "{stem}: a command past the capacity");
    }
}

/// The lengths of object threadgroup memory a kernel names are facts.
#[test]
fn a_kernels_object_threadgroup_memory_is_stated() {
    let name = ("icb_mesh_buffers", "icb_mesh_lengths");
    for stem in PROFILES {
        let (_, before) = records([2, 0, 0]);
        let slots = [vec![0; 16], vec![0; 16], bytes(&[1, 1, 1, 0])];
        let (_, facts) = encoded(name, stem, (&[RECORDS], &slots), &before);
        for (index, length) in [(0, 512), (1, 256)] {
            let fact = RuntimeFact::EncodedObjectMemory {
                index: Some(index),
                length: Some(length),
            };
            assert!(facts.contains(&fact), "{stem}: {fact:?} of {facts:?}");
        }
    }
}

/// A mesh draw and its object and mesh buffers leave a buffer of draws, and one of dispatches, as
/// they were.
#[test]
fn a_kernels_mesh_draw_leaves_a_buffer_of_other_commands() {
    let name = ("icb_mesh_buffers", "icb_mesh_slots");
    let words = [
        bytes(&[[4, 4, 1, 0], [2, 2, 1, 0], [2, 2, 1, 0]].concat()),
        bytes(&[1, 0, 0, 1]),
        vec![0; 16],
        vec![0; 16],
        vec![0; 16],
    ];
    let draws = IndirectDrawLayout::new(2, 1).expect("a layout");
    let dispatches = IndirectDispatchLayout::new(3).expect("a layout");
    for stem in PROFILES {
        for (header, length) in [
            (draws.header(3, NIL, NIL).to_vec(), draws.bytes(3)),
            (dispatches.header(3, NIL).to_vec(), dispatches.bytes(3)),
        ] {
            let mut before = vec![0xABu8; length as usize];
            before[..header.len()].copy_from_slice(&header);
            let (after, _) = encoded(name, stem, (&[RECORDS], &words), &before);
            assert!(after == before, "{stem}");
        }
    }
}
