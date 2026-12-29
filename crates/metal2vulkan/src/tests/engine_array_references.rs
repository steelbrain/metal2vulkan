//! Buffers and threadgroup memory declared as references and pointers to arrays.
//!
//! Apple's compiler types such a parameter as a pointer to the whole array, `[0 x T]` where the
//! declaration states no length, and states the size and the members of one element. Only its own
//! bitcode, whose pointers have types, says the first: the owned fixture
//! `forms/references_to_arrays` keeps it (`.air`) beside the opaque text (`.ll`) every other fixture
//! is read from. `forms/arrays_of_pointers` does so for arrays of pointers, of which the compiler
//! states one pointer's size beside the members of the struct it leads to.

use std::path::PathBuf;

use crate::pipeline::interface::Window;
use crate::pipeline::testing::{
    compile, fixtures_dir, link_and_validate, llvm_assemble, moltenvk, typed_module,
};
use crate::spirv::testing::committed_profiles;

/// A fixture whose bitcode has typed pointers, and its every function.
type Typed = (&'static str, &'static [&'static str]);

const REFERENCES: Typed = (
    "references_to_arrays",
    &[
        "reads_records",
        "writes_records",
        "reads_nested",
        "reads_rows",
        "reads_numbers",
        "shares_arrays",
        "follows_pointers",
        "reads_members",
        "places_corners",
        "shows_cells",
        "takes_many",
        "places_many",
        "shows_many",
    ],
);

const POINTERS: Typed = (
    "arrays_of_pointers",
    &[
        "follows_wide",
        "follows_wide_in_device",
        "follows_holders",
        "follows_twice",
        "follows_numbers",
    ],
);

/// The file of fixture `name` that ends in `suffix`: `air` as Apple's compiler wrote it.
fn file((name, _): Typed, suffix: &str) -> PathBuf {
    fixtures_dir().join(format!("forms/{name}.{suffix}"))
}

/// The bitcode with typed pointers.
fn typed(fixture: Typed) -> Vec<u8> {
    let path = file(fixture, "air");
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Each function gives, on every committed profile, the module and the interface its opaque text
/// gives, and one that links and validates.
#[test]
fn a_typed_array_pointer_changes_nothing_of_a_function() {
    let fixtures = [REFERENCES, POINTERS].map(|f| (f.1, typed(f), llvm_assemble(&file(f, "ll"))));
    let profiles = committed_profiles().expect("profiles");
    for ((entries, typed, opaque), (stem, p)) in
        (fixtures.iter()).flat_map(|f| profiles.iter().map(move |p| (f, p)))
    {
        for entry in *entries {
            let of = |bitcode: &[u8]| {
                let made = compile(bitcode, entry, p);
                made.unwrap_or_else(|e| panic!("{entry} on {stem}: {e}"))
            };
            let made = of(typed);
            link_and_validate(&made, p).unwrap_or_else(|e| panic!("{entry} on {stem}: {e}"));
            let other = of(opaque);
            assert_eq!(made.module, other.module, "{entry} on {stem}");
            assert_eq!(made.interface, other.interface, "{entry} on {stem}");
        }
    }
}

/// The bytes a bind of each buffer holds. An index the run computes reaches the whole of an array
/// of a known length and nothing past it; an array of no length, and one behind a pointer, whose
/// stated size is one element's, reach to the buffer's end, never no byte.
#[test]
fn an_array_of_no_length_reaches_to_its_buffers_end() {
    let first = |len| Window::Bounded { start: 0, len };
    let whole = Window::Whole;
    let cases: [(&str, &[Window]); 5] = [
        (
            "reads_records",
            &[whole, first(8), first(32), whole, first(32), whole, whole],
        ),
        ("writes_records", &[whole, first(32), whole]),
        ("reads_nested", &[whole, first(56), whole, whole]),
        (
            "reads_rows",
            &[whole, first(48), whole, whole, whole, whole],
        ),
        (
            "reads_numbers",
            &[whole, whole, first(128), first(48), whole, whole, whole],
        ),
    ];
    for (entry, want) in cases {
        let (plan, _) = typed_module(&typed(REFERENCES), entry, &moltenvk())
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        let mut held: Vec<_> = (plan.slots.iter().flatten())
            .map(|s| (s.slot.index, s.window))
            .collect();
        held.sort_by_key(|(index, _)| *index);
        let want: Vec<_> = (0u32..).zip(want.iter().copied()).collect();
        assert_eq!(held, want, "{entry}");
    }
}
