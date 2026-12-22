//! The bit-field functions as Metal 1.2 and 2.0 compile them: calls of the runtime routines
//! `___metal_extract_bits_<T>`, `___metal_insert_bits_<T>_<T>` and `___metal_reverse_bits_<T>`
//! where later versions call `air.` functions. The owned fixture `bits_routines` calls each at the
//! six integer types; on the CPU SPIR-V interpreter every thread's words are those computed here
//! from MSL's definitions, for fields of every kind the width allows, the empty and the whole one
//! too. `llvm-as` assembles the fixture; without it the test skips visibly.

use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    compile, engine_dir, link_and_validate, llvm_assemble, profile, typed_module, AssembleError,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};

const ENTRY: &str = "bits_routines";
const THREADS: u32 = 64;
/// The words a thread writes: three `uint4` for each of the six types.
const WORDS: usize = 72;

/// Each type in the kernel's order: its width, its lanes and whether it is signed.
const TYPES: [(u32, usize, bool); 6] = [
    (32, 1, true),
    (16, 2, true),
    (8, 3, true),
    (32, 4, false),
    (16, 1, false),
    (8, 2, false),
];

/// The `k`th word of a fixed sequence.
fn word(k: u32) -> u32 {
    (k.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995)
        .wrapping_mul(0x85eb_ca6b)
        .rotate_left(k % 31)
}

/// The fields' picks: the empty and the whole field of each width, then the sequence.
fn picks() -> Vec<[u32; 2]> {
    let edges = [[0, 0], [0, 32], [0, 16], [0, 8], [32, 0], [16, 0], [8, 0]];
    let rest = (edges.len() as u32..THREADS).map(|i| [word(1000 + 2 * i), word(1001 + 2 * i)]);
    edges.into_iter().chain(rest).collect()
}

/// `value`'s low `width` bits widened as the type does, sign- or zero-extended.
fn widened(value: u32, width: u32, signed: bool) -> u32 {
    let up = 32 - width;
    if signed {
        ((value << up) as i32 >> up) as u32
    } else {
        value << up >> up
    }
}

/// The three answers of lanes `x` and `y` for the field of `bits` bits from bit `offset`.
fn answers(x: u32, y: u32, offset: u32, bits: u32, width: u32, signed: bool) -> [u32; 3] {
    let low = |n: u32| if n == 32 { u32::MAX } else { (1 << n) - 1 };
    let field = x.checked_shr(offset).unwrap_or(0) & low(bits);
    let extracted = if bits == 0 {
        0
    } else {
        widened(field, bits, signed)
    };
    let mask = low(bits).checked_shl(offset).unwrap_or(0);
    let inserted = x & !mask | y.checked_shl(offset).unwrap_or(0) & mask;
    let reversed = x.reverse_bits() >> (32 - width);
    [extracted, inserted, reversed].map(|v| widened(v, width, signed))
}

fn reference(input: &[u32], picks: &[[u32; 2]]) -> Vec<u32> {
    let mut out = Vec::new();
    for (lanes, [at, count]) in input.as_chunks::<8>().0.iter().zip(picks) {
        for (width, n, signed) in TYPES {
            let offset = at % (width + 1);
            let bits = count % (width + 1 - offset);
            let mut rows = [[0; 4]; 3];
            for lane in 0..n {
                let (x, y) = (lanes[lane], lanes[4 + lane]);
                let low = widened(u32::MAX, width, false);
                let got = answers(x & low, y & low, offset, bits, width, signed);
                for (row, v) in rows.iter_mut().zip(got) {
                    row[lane] = v;
                }
            }
            out.extend(rows.concat());
        }
    }
    out
}

#[test]
fn the_bit_field_routines_answer_as_metals_functions() {
    let bc = match llvm_assemble(&engine_dir().join("bits_routines.ll")) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("bits_routines: {why}"),
    };
    let input: Vec<u32> = (0..8 * THREADS).map(word).collect();
    let picks = picks();
    let want = reference(&input, &picks);
    let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for stem in ["moltenvk-m3", "runtime-floor", "amd-780m-radv"] {
        let p = profile(stem).expect("profile");
        let artifact = compile(&bc, ENTRY, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&artifact, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (plan, m) = typed_module(&bc, ENTRY, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let buffers = [
            bytes(&input),
            bytes(picks.as_flattened()),
            vec![0xab; 4 * WORDS * THREADS as usize],
        ];
        let resources = Resources {
            buffers: (0..)
                .zip(buffers)
                .map(|(index, bytes)| Buffer {
                    slot: Some(ResourceSlot {
                        stage: Stage::Kernel,
                        kind: ResourceKind::Buffer,
                        index,
                    }),
                    address: None,
                    bytes,
                })
                .collect(),
            push: vec![0; plan.push.push_range.map_or(0, |(_, end)| end as usize)],
            spec: crate::pipeline::threadgroup_constants([THREADS, 1, 1])
                .into_iter()
                .collect(),
        };
        let resources = super::identity_harness::bind(&m, resources, &Default::default());
        let out = run(&m, &Config::default(), resources).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let got: Vec<u32> = out.buffers[2]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            let (thread, at) = (i / WORDS, i % WORDS);
            let (kind, function) = (TYPES[at / 12], ["extract", "insert", "reverse"][at / 4 % 3]);
            assert_eq!(
                got,
                want,
                "{stem}: {function} of {kind:?}, thread {thread} lane {} with {:?}",
                at % 4,
                picks[thread]
            );
        }
        assert_eq!(got.len(), want.len());
    }
}
