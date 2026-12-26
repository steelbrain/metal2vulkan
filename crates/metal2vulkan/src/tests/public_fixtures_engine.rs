//! Every public fixture's modules are valid, on every committed profile.
//!
//! Every `.ll` fixture at the top level of `validation/fixtures/public/` and in its `engine/`
//! directory is assembled to bitcode (`llvm-as`; a typed-pointer `.air.ll` through `xcrun
//! metal-as`), and every entry point its ABI declares is compiled for every committed profile, as
//! `Device::from_queries` derives it, with no function constants and default lowering inputs. A
//! compiled function is linked, relocated and passes L3 (requirements within the profile and
//! `spirv-val` under the profile's environment; `G-val`), and its module takes nothing of
//! `VK_KHR_workgroup_memory_explicit_layout` (`engine_workgroup_layout`). A typed refusal passes.
//! Everything else (an internal error, a transient budget or cancellation, or a module that fails
//! either) is a translator bug and fails the test. The sweep reads no table, so a red part is never a bless due.
//!
//! Which entry compiles and which is refused, and why, is the golden table's
//! (`super::golden_hashes`), whose cells are over the same fixtures and profiles.
//!
//! The sweep is split so nextest runs it in parallel, and so the fixtures that need macOS are
//! apart from those that do not: the `llvm_as` parts take the `llvm-as` fixtures, the `metal_as`
//! parts the typed-pointer `.air.ll` ones, which skip visibly off macOS. Each part takes the
//! fixtures whose position among its assembler's fixtures is its number modulo the part count.

use std::path::{Path, PathBuf};

use crate::device::DeviceProfile;
use crate::error::{DescriptorError, Error, Needs};
use crate::pipeline::testing::{
    compile, engine_dir, fixtures_dir, link_and_validate, ll_files, metal_assemble, meter,
    try_llvm_assemble, AssembleError,
};
use crate::spirv::testing::{every_committed_profile, first_of_each_compile};
use crate::tests::engine_workgroup_layout::assert_no_explicit_layout;

/// Every fixture as (name, path): its file name, after `engine/` for one of that directory.
pub(super) fn fixtures() -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for (prefix, dir) in [("", fixtures_dir()), ("engine/", engine_dir())] {
        for p in ll_files(&dir) {
            let name = p.file_name().unwrap().to_str().unwrap();
            out.push((format!("{prefix}{name}"), p));
        }
    }
    out
}

/// The bitcode of a fixture: typed-pointer `.air.ll` through `metal-as`, the rest through
/// `llvm-as`.
pub(super) fn assemble(path: &Path) -> Result<Vec<u8>, AssembleError> {
    if is_metal_as(path) {
        metal_assemble(path)
    } else {
        try_llvm_assemble(path).map_err(|error| AssembleError::Rejected(error.rejection()))
    }
}

/// The text of a refusal, without its input location; `None` for an outcome that is a translator bug.
pub(super) fn refusal(e: &Error) -> Option<String> {
    Some(match e {
        Error::Unsupported(u) => {
            let needs = match &u.needs {
                Needs::AnyOf(alts) => format!("AnyOf{alts:?}"),
                Needs::NotImplemented => "NotImplemented".to_owned(),
                Needs::NotRepresentable => "NotRepresentable".to_owned(),
            };
            format!("Unsupported{{{:?}; {needs}}}", u.feature)
        }
        Error::NeedsInput(i) => format!("NeedsInput{{{i:?}}}"),
        Error::InvalidInput(i) => format!("InvalidInput{{{:?}}}", i.kind),
        Error::LimitExceeded(l) => format!("LimitExceeded{{{l:?}}}"),
        // Two arguments at one index, which Metal refuses too: a function whose index comes from a
        // function constant compiles here with none.
        Error::InvalidDescriptor(d @ DescriptorError::OverlappingArgument { .. }) => {
            format!("InvalidDescriptor{{{d:?}}}")
        }
        _ => return None,
    })
}

/// Check `entry` of `bitcode` on profile `p`: whether it compiled, to a module that passes L3; a
/// typed refusal did not.
fn compiles(bitcode: &[u8], fixture: &str, entry: &str, stem: &str, p: &DeviceProfile) -> bool {
    match compile(bitcode, entry, p) {
        Ok(a) => {
            assert_no_explicit_layout(&format!("{fixture} {entry} on {stem}"), &a);
            link_and_validate(&a, p)
                .unwrap_or_else(|why| panic!("{fixture} {entry} on {stem}: L3 failed: {why}"));
            true
        }
        Err(e) => {
            assert!(
                refusal(&e).is_some(),
                "{fixture} {entry} on {stem}: translator bug: {e}"
            );
            false
        }
    }
}

/// The entry points of `bitcode`; none where its ABI does not decode, a typed refusal, and in a
/// library of visible functions alone.
fn entries(name: &str, bitcode: &[u8]) -> Vec<String> {
    match crate::air::decode(bitcode, &mut meter()).map_err(Error::from) {
        Ok(d) => {
            let functions = d.abi.entries.len() + d.abi.visible_functions.len();
            assert!(functions > 0, "{name}: no function");
            d.abi.entries.iter().map(|e| e.name.to_string()).collect()
        }
        Err(e) => {
            assert!(refusal(&e).is_some(), "{name}: decode: translator bug: {e}");
            eprintln!("{name}: decode: {e}");
            Vec::new()
        }
    }
}

/// Part `part` of `of` of the fixtures `metal_as` selects (the `.air.ll` ones, or the others).
fn check_part(metal_as: bool, part: usize, of: usize) {
    let profiles = every_committed_profile().expect("committed profiles");
    let firsts = first_of_each_compile(profiles.iter().map(|(_, p)| p));
    let (mut valid, mut refused, mut skipped) = (0usize, 0usize, 0usize);
    let selected = fixtures()
        .into_iter()
        .filter(|(_, path)| is_metal_as(path) == metal_as)
        .skip(part)
        .step_by(of);
    for (name, path) in selected {
        let bitcode = match assemble(&path) {
            Ok(b) => b,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED {name}: {why}");
                skipped += 1;
                continue;
            }
            Err(AssembleError::Rejected(why)) => {
                eprintln!("{name}: assembler rejected the fixture: {why}");
                continue;
            }
        };
        for entry in entries(&name, &bitcode) {
            let mut compiled: Vec<bool> = Vec::with_capacity(profiles.len());
            for (at, (stem, p)) in profiles.iter().enumerate() {
                compiled.push(match firsts[at] {
                    first if first < at => compiled[first],
                    _ => compiles(&bitcode, &name, &entry, stem, p),
                });
            }
            let modules = compiled.iter().filter(|ok| **ok).count();
            valid += modules;
            refused += compiled.len() - modules;
        }
    }
    if skipped > 0 {
        eprintln!("SKIPPED {skipped} fixture(s) whose assembler is not installed");
    }
    eprintln!("{valid} module(s) valid, {refused} refusal(s)");
    assert!(
        valid > 0 || skipped > 0,
        "no fixture of this part compiled to a module"
    );
}

/// Whether `path` is a typed-pointer `.air.ll` fixture, which `metal-as` assembles ([`assemble`]).
fn is_metal_as(path: &Path) -> bool {
    path.to_str().is_some_and(|s| s.ends_with(".air.ll"))
}

/// One test per part, so nextest runs the parts at once.
macro_rules! parts {
    ($metal_as:expr, $of:expr; $($test:ident = $part:expr),* $(,)?) => {
        $(
            #[test]
            fn $test() {
                super::check_part($metal_as, $part, $of);
            }
        )*
    };
}

/// The fixtures `llvm-as` assembles, on every host.
mod llvm_as {
    parts!(false, 8; part_1_of_8 = 0, part_2_of_8 = 1, part_3_of_8 = 2, part_4_of_8 = 3,
        part_5_of_8 = 4, part_6_of_8 = 5, part_7_of_8 = 6, part_8_of_8 = 7);
}

/// The typed-pointer `.air.ll` fixtures `metal-as` assembles: checked on macOS, skipped visibly
/// elsewhere.
mod metal_as {
    parts!(true, 4; part_1_of_4 = 0, part_2_of_4 = 1, part_3_of_4 = 2, part_4_of_4 = 3);
}
