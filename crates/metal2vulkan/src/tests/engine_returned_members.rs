//! Structs a helper returns by value, as Metal's compiler emits them: the owned fixtures
//! `engine/returned_plain_members`, `engine/joined_view_pointers` and
//! `shader_programs/returned_structs`, the last optimized and not.
//!
//! - `rpm_pair` and `rpm_weights`: a helper kept out of line returns a struct of a texture and a
//!   struct of floats (`Pair {float a, b}`, or `Weights {float w[2]}`), built by insertions two or
//!   three members deep; the kernel extracts the struct of floats whole, then its floats.
//! - `jvp_views`: two calls of a helper returning `View {device float *data; uint count;}`, one on a
//!   buffer argument's pointer and one on the pointer an argument buffer holds, joined in a phi of
//!   the struct; the kernel reads through the joined pointer.
//! - `rs_picked`, `rs_copied`, `rs_changed` and `rs_looped`: a helper returns a struct of 265 numbers,
//!   more than lowering holds as one value, so each number read is a value of its own
//!   (`canon::members`). The words are worked out here from the source, and compared with Metal's by
//!   the conformance case `structs-of-many-numbers-returned` but for `rs_looped`, which Metal answers
//!   wrongly.
//!
//! Each returned struct of the first two holds a pointer, so a phi of two is one of each member read
//! (`canon::members`), the struct of floats a member of its own, made by the insertions into it. On
//! every committed identity profile, with buffer arguments reached at their addresses and through the
//! bound-buffer form where the profile answers its query, each entry of theirs compiles to a module that
//! links and passes L3, with no such struct left to read a member of. `jvp_views`' values on Metal and
//! Vulkan are its authored case
//! (`struct-of-a-pointer-joined-from-a-buffer-argument-and-an-argument-buffer-field-per-thread`).
//!
//! No GPU is used.

use super::engine_constant_data::output;
use super::engine_word_phases::{bound_identity_profiles, identity_profiles};
use crate::lower::select::LowerInputs;
use crate::pipeline::testing::{
    compile_kept, compile_with, engine_dir, engine_fixture, link_and_validate, llvm_assemble,
};
use crate::spirv::testing::committed_profiles;

/// Each fixture, and its entries.
const ENTRIES: [(&str, &str); 3] = [
    ("returned_plain_members", "rpm_pair"),
    ("returned_plain_members", "rpm_weights"),
    ("joined_view_pointers", "jvp_views"),
];

/// Each entry, on every identity profile: a module that links and passes L3, made of no struct that
/// holds a pointer.
#[test]
fn returned_structs_compile_a_member_at_a_time() {
    let mut failures = Vec::new();
    for (stem, entry) in ENTRIES {
        let bc = engine_fixture(stem);
        for (name, p) in identity_profiles()
            .into_iter()
            .chain(bound_identity_profiles())
        {
            let at = format!("{entry} on {name}");
            match compile_with(&bc, entry, &p, &LowerInputs::new()) {
                Ok(a) => {
                    let pointers = |s: &&String| s.starts_with("arith.aggregate.");
                    if let Some(left) = a.strategies.entries.keys().find(pointers) {
                        failures.push(format!("{at}: {left}"));
                    }
                    if let Err(e) = link_and_validate(&a, &p) {
                        failures.push(format!("{at}: {e}"));
                    }
                }
                Err(e) => failures.push(format!("{at}: {e}")),
            }
        }
    }
    for f in &failures {
        println!("{f}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

/// `Table` of `returned_structs`: each entry's lanes, pair and kind, the rows and the count.
#[derive(Clone)]
struct Table {
    entries: Vec<([u32; 4], [u32; 2], u32)>,
    rows: Vec<[u32; 3]>,
    count: u32,
}

impl Table {
    /// The struct at `words`, 32 bytes an entry and 16 a row.
    fn read(words: &[u32]) -> Table {
        let entry = |e: &[u32]| {
            let pair = [e[4] & 0xFFFF, e[4] >> 16];
            ([e[0], e[1], e[2], e[3]], pair, e[5] & 0xFF)
        };
        Table {
            entries: words[..288].chunks(8).map(entry).collect(),
            rows: words[288..304]
                .chunks(4)
                .map(|r| [r[0], r[1], r[2]])
                .collect(),
            count: words[304],
        }
    }

    /// `picked`: one of the two given, or one made of `k`.
    fn picked(given: &[u32], k: u32) -> Table {
        match k {
            0 => Table::read(&given[..308]),
            1 => Table::read(&given[308..]),
            _ => Table {
                entries: (0..36).map(|i| ([i, k, i * k, 1], [i, k], i + k)).collect(),
                rows: vec![[0; 3]; 4],
                count: k,
            },
        }
    }

    /// `changed`: an entry's lanes, another's kind and a row replaced, and one more counted.
    fn changed(mut self, at: u32) -> Table {
        let lanes = &mut self.entries[(at % 36) as usize].0;
        for (lane, by) in lanes.iter_mut().zip([1, 2, 3, at]) {
            *lane = lane.wrapping_add(by);
        }
        self.entries[(at.wrapping_add(7) % 36) as usize].2 = at & 0xFF;
        self.rows[(at % 4) as usize] = [at; 3];
        self.count = self.count.wrapping_add(1);
        self
    }

    /// `summed`.
    fn summed(&self, seed: u32) -> u32 {
        let mut sum = seed;
        for (i, (l, pair, kind)) in (0u32..).zip(&self.entries) {
            sum = (sum.wrapping_mul(31).wrapping_add(l[0]))
                .wrapping_add(l[1] ^ l[2])
                .wrapping_add(l[3].wrapping_mul(i))
                .wrapping_add(pair[0] * 7 + pair[1] + kind);
        }
        for (i, r) in (0u32..).zip(&self.rows) {
            sum = (sum.wrapping_mul(17).wrapping_add(r[0]))
                .wrapping_add(r[1].wrapping_mul(3))
                .wrapping_add(r[2] ^ i);
        }
        sum.wrapping_add(self.count)
    }
}

/// The word that thread `t` of the kernel `name` of `returned_structs` writes.
fn answered(name: &str, given: &[u32], t: u32) -> u32 {
    let picked = |k| Table::picked(given, k);
    match name {
        "rs_picked" => picked(t % 4).summed(1),
        "rs_copied" => {
            let (a, b) = (picked((t + 1) % 3), picked(t % 2));
            let seed = a.entries[t as usize].0[1].wrapping_add(b.rows[(t & 3) as usize][2]);
            if t & 2 != 0 { a } else { b }.summed(seed)
        }
        "rs_changed" => picked(t % 3).changed(t).summed(t),
        _ => (0..1 + (t & 3))
            .fold(picked(t & 1), |table, i| {
                let at = table.count.wrapping_add(i);
                table.changed(at)
            })
            .summed(5),
    }
}

/// A function that returns more than 256 numbers in a struct by value is compiled on each profile,
/// optimized and not: read, one of two chosen, taken and returned with places replaced, and in a
/// loop. The words are the source's.
#[test]
fn a_struct_of_more_than_256_numbers_is_returned_by_value() {
    let given: Vec<u32> = (0..616u32).map(|i| i.wrapping_mul(0x9E37_79B1)).collect();
    for library in ["returned_structs", "returned_structs_unoptimized"] {
        let bc = llvm_assemble(&engine_dir().join(format!("../shader_programs/{library}.ll")));
        for (stem, p) in committed_profiles().expect("profiles") {
            for name in ["rs_picked", "rs_copied", "rs_changed", "rs_looped"] {
                let what = format!("{stem} {library} {name}");
                let (a, plan, m) =
                    compile_kept(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                let want: Vec<u32> = (0..8).map(|t| answered(name, &given, t)).collect();
                assert_eq!(output(&plan, &m, 8, &given), want, "{what}");
            }
        }
    }
}
