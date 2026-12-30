//! A library built for an older macOS translates as the same source built for macOS 26 does.
//!
//! Apple's compiler writes other metadata and other intrinsic declarations for older deployment
//! targets, down to macOS 10.11: no address space on a buffer up to macOS 12, a placeholder key on
//! an attribute up to 10.15, `air.thread_execution_width` up to Metal 2.4, a texture's reads
//! without its access or without the residency they return, and so on. Each fixture of
//! `fixtures/public/old_targets/` is another fixture's source built for one of those targets (its
//! `metal-source` line), and together they hold every node shape and every declaration the
//! public sources get from targets 10.11 to 15 and not from 26.

use crate::budget::Budget;
use crate::library::Library;
use crate::pipeline::testing::{compile, llvm_assemble, profile};
use metal2vulkan_devtools::fixtures_dir;
use std::path::Path;

/// What differs in the text of a fixture alone, and not in its library's bitcode: up to macOS 12
/// only the type that holds a pointer in an argument buffer says it is a `constant` one, and the
/// text's pointers are opaque, where the bitcode's are typed. So a reflection of the text takes such
/// a member for a `device` one, and gives the pointee's own alignment where a `constant` one's is at
/// least 4: 2 for the `constant ushort *` members of `walks_4`, the only function of its fixture
/// with a `constant` pointer to less than 4 bytes.
const UNTYPED: [&str; 2] = [
    "reflection_void_buffers_10_13: ",
    "stage_graphs_11: walks_4",
];

/// The functions of the library at `path` and its bitcode, or its refusal.
fn library(path: &Path) -> Result<(Vec<u8>, Library), String> {
    let bitcode = llvm_assemble(path);
    let library = Library::from_air(&bitcode).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((bitcode, library))
}

/// What `error` refuses, without the instruction that is it: the two builds number theirs apart.
fn refused(error: crate::error::Error) -> String {
    let text = error.to_string();
    text.split(" at ").next().unwrap_or_default().to_owned()
}

/// Each function of an old build has the reflection and the interface of today's build, or its
/// refusal.
#[test]
fn a_library_for_an_older_macos_translates_as_todays_does() {
    let public = fixtures_dir();
    let p = profile("nvidia-rtx5080-laptop").expect("profile");
    let mut held = 0;
    let mut differ = Vec::new();
    let listed = std::fs::read_dir(public.join("old_targets")).expect("the fixtures");
    let mut stubs: Vec<_> = (listed.map(|entry| entry.expect("an entry").path()))
        .filter(|path| {
            let name = path.file_name().expect("a name").to_string_lossy();
            name.ends_with(".metal") && !name.starts_with('.')
        })
        .collect();
    stubs.sort();
    for stub in stubs {
        let text = std::fs::read_to_string(&stub).expect("the source");
        let source = (text.lines())
            .find_map(|line| line.strip_prefix("// metal-source: "))
            .unwrap_or_else(|| panic!("{}: no metal-source line", stub.display()));
        let today = public.join(format!("{source}.ll"));
        let (then, now) = (library(&stub.with_extension("ll")), library(&today));
        let ((old_bitcode, old), (bitcode, today)) = match (then, now) {
            (Ok(then), Ok(now)) => (then, now),
            (Err(refused), _) | (_, Err(refused)) => {
                differ.push(refused);
                continue;
            }
        };
        for info in old.functions() {
            let name = info.name;
            // A source holds some of its functions from a later language standard alone.
            let Ok(now) = today.function(name) else {
                continue;
            };
            let then = old.function(name).expect("a listed function");
            let what = format!("{}: {name}", stub.file_stem().unwrap().to_string_lossy());
            let budget = Budget::default();
            let reflected =
                |of: &crate::library::Function| (of.reflection(&budget)).map_err(refused);
            let (a, b) = (reflected(&then), reflected(&now));
            if a != b && !UNTYPED.iter().any(|untyped| what.starts_with(untyped)) {
                differ.push(format!("{what}: reflection\n  {a:?}\n  {b:?}"));
            }
            let compiled = |bitcode: &[u8]| {
                (compile(bitcode, name, &p).map(|artifact| artifact.interface.clone()))
                    .map_err(refused)
            };
            let (a, b) = (compiled(&old_bitcode), compiled(&bitcode));
            if a != b {
                differ.push(format!("{what}: interface\n  {a:?}\n  {b:?}"));
            }
            held += 1;
        }
    }
    assert!(held > 200, "{held} functions compared");
    assert!(
        differ.is_empty(),
        "{} differ:\n{}",
        differ.len(),
        differ.join("\n")
    );
}
