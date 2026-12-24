//! Function records as writers before LLVM 3.7 spell them translate as their modern spellings do.
//!
//! Those writers state no type where a typed pointer operand has it: an `alloca` names the pointer
//! type it yields, and a load, store, `getelementptr` or call takes its type from its pointer's
//! pointee. No assembler at hand writes them, so [`respell`] re-emits a module's function blocks in
//! them, and the result goes through module version 1 ([`to_version_1`]), which those writers
//! wrote. Every engine fixture with an `alloca` (`llvm-as`, whose pointers are opaque: only its
//! `alloca`s are respelled, over pointer types added to its type table) and every `.air` of the
//! engine directory (whose pointers are typed: each record above it holds is) decodes to the module
//! and ABI of its own bitcode, and each entry point translates to the same SPIR-V, which passes L3
//! (`spirv-val`), or is refused alike.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use super::module_version_1::{
    decode, is_typed, ll_files, next, to_version_1, typed, write_record, BitWriter, Item,
    FUNCTION_BLOCK, PROFILE,
};
use crate::air::bitstream::Reader;
use crate::air::container::bitcode_stream;
use crate::budget::{Budget, Meter};
use crate::pipeline::testing::{compile, engine_dir, link_and_validate, llvm_assemble};
use crate::spirv::testing::committed_profiles;
use crate::tests::golden_hashes::parallel;

const TYPE_BLOCK: u32 = 17;
const TYPE_NUMENTRY: u32 = 1;
const TYPE_POINTER: u32 = 8;
const TYPE_STRUCT_NAME: u32 = 19;
const TYPE_OPAQUE_POINTER: u32 = 25;
const GEP_OLD: u32 = 4;
const ALLOCA: u32 = 19;
const LOAD: u32 = 20;
const STORE_OLD: u32 = 24;
const INBOUNDS_GEP_OLD: u32 = 30;
const CALL: u32 = 34;
const GEP: u32 = 43;
const STORE: u32 = 44;
const ALLOCA_EXPLICIT_TYPE: u64 = 1 << 6;
const CALL_EXPLICIT_TYPE: u64 = 1 << 15;
const CALL_FMF: u64 = 1 << 17;

/// What the respelling needs of a module's types.
#[derive(Default)]
struct Types {
    /// The entries of its type table.
    count: u64,
    /// The entry of the typed pointer to each entry, in address space 0.
    pointer_to: BTreeMap<u64, u64>,
    /// The table holds an opaque pointer.
    opaque: bool,
    /// The entries its `alloca`s allocate.
    allocated: BTreeSet<u64>,
}

/// Read the types and `alloca`s of `stream`.
fn types(stream: &[u8], m: &mut Meter) -> Types {
    let mut r = Reader::new(stream).expect("a bitstream");
    let (mut types, mut open) = (Types::default(), Vec::new());
    loop {
        match next(&mut r, m) {
            Item::Block(id) => open.push(id),
            Item::End => drop(open.pop()),
            Item::Stream => return types,
            Item::Record(code, ops, _) => match (open.last(), code) {
                (Some(&TYPE_BLOCK), TYPE_NUMENTRY | TYPE_STRUCT_NAME) => {}
                (Some(&TYPE_BLOCK), _) => {
                    if code == TYPE_POINTER && ops[1] == 0 {
                        types.pointer_to.insert(ops[0], types.count);
                    }
                    types.opaque |= code == TYPE_OPAQUE_POINTER;
                    types.count += 1;
                }
                (Some(&FUNCTION_BLOCK), ALLOCA) => {
                    assert_ne!(ops[3] & ALLOCA_EXPLICIT_TYPE, 0, "a modern alloca");
                    types.allocated.insert(ops[0]);
                }
                _ => {}
            },
        }
    }
}

/// Function record `code` with `ops` as a writer before LLVM 3.7 spells it, or as it is.
fn old_record(code: u32, mut ops: Vec<u64>, types: &Types) -> (u32, Vec<u64>) {
    // A relative operand at or past the next value is a forward reference, its type after it.
    let forward = |op: u64| (op as u32 as i32) <= 0;
    match code {
        ALLOCA => {
            ops[0] = types.pointer_to[&ops[0]];
            ops[3] &= !ALLOCA_EXPLICIT_TYPE;
            (ALLOCA, ops)
        }
        _ if types.opaque => (code, ops),
        LOAD => {
            ops.remove(1 + usize::from(forward(ops[0])));
            (LOAD, ops)
        }
        STORE => {
            let value = 1 + usize::from(forward(ops[0]));
            if forward(ops[value]) {
                ops.remove(value + 1);
            }
            (STORE_OLD, ops)
        }
        GEP if ops[0] <= 1 => {
            let code = [GEP_OLD, INBOUNDS_GEP_OLD][ops[0] as usize];
            ops.drain(..2);
            (code, ops)
        }
        CALL if ops[1] & CALL_EXPLICIT_TYPE != 0 => {
            ops.remove(2 + usize::from(ops[1] & CALL_FMF != 0));
            ops[1] &= !CALL_EXPLICIT_TYPE;
            (CALL, ops)
        }
        _ => (code, ops),
    }
}

/// `bitcode` with its function records in the old spellings, and how many it has of each record
/// respelled.
fn respell(bitcode: &[u8]) -> (Vec<u8>, BTreeMap<u32, usize>) {
    let (_, stream) = bitcode_stream(bitcode).expect("a bitcode stream");
    let mut m = Meter::new(&Budget::default());
    let mut types = types(stream, &mut m);
    let missing: Vec<u64> = types
        .allocated
        .iter()
        .copied()
        .filter(|t| !types.pointer_to.contains_key(t))
        .collect();
    for (at, &t) in (types.count..).zip(&missing) {
        types.pointer_to.insert(t, at);
    }
    let mut r = Reader::new(stream).expect("a bitstream");
    let mut w = BitWriter::new();
    let (mut open, mut spelled) = (Vec::new(), BTreeMap::new());
    loop {
        match next(&mut r, &mut m) {
            Item::Block(id) => {
                open.push(id);
                w.enter(id);
            }
            Item::End => {
                if open.pop() == Some(TYPE_BLOCK) {
                    for &t in &missing {
                        w.record(TYPE_POINTER, &[t, 0]);
                    }
                }
                w.end();
            }
            Item::Stream => return (w.finish(), spelled),
            Item::Record(code, mut ops, blob) => match open.last() {
                Some(&TYPE_BLOCK) if code == TYPE_NUMENTRY => {
                    ops[0] += missing.len() as u64;
                    w.record(code, &ops);
                }
                Some(&FUNCTION_BLOCK) => {
                    let (old, respelled) = old_record(code, ops.clone(), &types);
                    if (old, &respelled) != (code, &ops) {
                        *spelled.entry(old).or_insert(0) += 1;
                    }
                    w.record(old, &respelled);
                }
                _ => write_record(&mut w, code, &ops, blob),
            },
        }
    }
}

/// `bitcode` as a writer before LLVM 3.7 wrote it: its function records in the old spellings, in
/// module version 1.
pub(super) fn old_spelling(bitcode: &[u8]) -> Vec<u8> {
    to_version_1(&respell(bitcode).0, None).0
}

#[test]
fn records_of_writers_before_llvm_3_7_translate_as_their_modern_spellings() {
    let profiles = committed_profiles().expect("committed profiles");
    let (_, p) = profiles
        .iter()
        .find(|(stem, _)| stem == PROFILE)
        .unwrap_or_else(|| panic!("no committed profile {PROFILE}"));
    let texts = ll_files(&engine_dir()).into_iter().filter(|path| {
        let text = std::fs::read_to_string(path).expect("a fixture's text");
        !is_typed(path) && text.contains(" = alloca ")
    });
    let airs = std::fs::read_dir(engine_dir())
        .expect("the engine fixtures")
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|x| x == "air"));
    let paths: Vec<PathBuf> = texts.chain(airs).collect();
    let results = parallel(paths.len(), |i| {
        let path = &paths[i];
        let modern = if path.extension().is_some_and(|x| x == "air") {
            std::fs::read(path).expect("a fixture's bitcode")
        } else {
            llvm_assemble(path)
        };
        let (_, spelled) = respell(&modern);
        let old = old_spelling(&modern);
        let a = decode(&modern).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        let b = decode(&old).unwrap_or_else(|e| panic!("{path:?}: the old spelling: {e}"));
        assert!(
            a == b,
            "{path:?}: the old spelling decodes to another module"
        );
        let mut translated = 0;
        for entry in a.abi.entries.iter().map(|e| e.name.to_string()) {
            match (compile(&modern, &entry, p), compile(&old, &entry, p)) {
                (Ok(a), Ok(b)) => {
                    let words = |a| {
                        link_and_validate(a, p)
                            .unwrap_or_else(|why| panic!("{path:?} {entry}: L3 failed: {why}"))
                            .1
                    };
                    assert!(
                        words(&a) == words(&b),
                        "{path:?} {entry}: the old spelling translates otherwise"
                    );
                    translated += 1;
                }
                (Err(a), Err(b)) => {
                    assert_eq!(typed(&a, path), typed(&b, path), "{path:?} {entry}");
                }
                (a, b) => panic!(
                    "{path:?} {entry}: modern {:?}, old {:?}",
                    a.map(|_| ()),
                    b.map(|_| ())
                ),
            }
        }
        (spelled, translated)
    });
    // By record, the fixtures respelled with it, its records, and the entry points translated of
    // those fixtures.
    let mut by_code: BTreeMap<u32, [usize; 3]> = BTreeMap::new();
    for (spelled, translated) in results {
        for (code, n) in spelled {
            let row = by_code.entry(code).or_default();
            row[0] += 1;
            row[1] += n;
            row[2] += translated;
        }
    }
    eprintln!("code: [fixtures, records, entry points translated]: {by_code:?}");
    for code in [ALLOCA, LOAD, STORE_OLD, INBOUNDS_GEP_OLD, CALL] {
        let translated = by_code.get(&code).map_or(0, |row| row[2]);
        assert!(
            translated > 0,
            "no entry point with record {code} translated"
        );
    }
}
