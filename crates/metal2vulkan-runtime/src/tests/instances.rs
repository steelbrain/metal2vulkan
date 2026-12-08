//! Every device test makes its instance through `tests::validation` (`instance`, under the layer,
//! or `bare`, without it): there an instance takes the driver library a job names in
//! `M2V_DIRECT_DRIVER` (the Mesa Mac driver on the M3), as a consumer that ships its driver does,
//! and elsewhere the drivers the loader finds. An instance a test makes with `Instance::new`
//! itself takes the loader's drivers whatever the job names, which on the M3 is a device below
//! the runtime's floor, so a test of that device opens another.
//!
//! The check reads every source file under `src/tests/` and finds `Instance::new(` where no path
//! qualifies it (`ash`'s instance-level extension tables are `<extension>::Instance::new`), with
//! line comments removed. `validation.rs` alone may hold it; this file names it only to find it.

use crate::tests::crate_dir;

/// The file that makes the tests' instances.
const MAKER: &str = "validation.rs";
/// This file, whose scan and its own test name the call they look for.
const SCAN: &str = "instances.rs";

/// The lines of `text` that call the runtime's `Instance::new` with no path before it, as
/// `line: text`, line comments removed.
fn unqualified_makes(text: &str) -> Vec<String> {
    const CALL: &str = "Instance::new(";
    let mut out = Vec::new();
    for (at, line) in text.lines().enumerate() {
        let code = line.split("//").next().unwrap_or("");
        let mut rest = code;
        let mut offset = 0;
        while let Some(found) = rest.find(CALL) {
            let start = offset + found;
            if !code[..start].ends_with("::") {
                out.push(format!("{}: {}", at + 1, line.trim()));
                break;
            }
            offset = start + CALL.len();
            rest = &code[offset..];
        }
    }
    out
}

/// No test source but [`MAKER`] makes an instance with `Instance::new` (this one, [`SCAN`], only
/// names the call): every other test's instance comes through it, on the driver the job names.
#[test]
fn every_test_instance_comes_through_the_validation_module() {
    let dir = crate_dir().join("src").join("tests");
    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|error| panic!("reading {}: {error}", dir.display()))
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "rs"))
        .collect();
    entries.sort();
    assert!(
        entries.iter().any(|path| path.ends_with(MAKER)),
        "no {MAKER} under {}",
        dir.display()
    );
    let mut found = Vec::new();
    for path in &entries {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if name == MAKER || name == SCAN {
            continue;
        }
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
        found.extend(
            unqualified_makes(&text)
                .into_iter()
                .map(|line| format!("{name}:{line}")),
        );
    }
    assert!(
        found.is_empty(),
        "instances made outside {MAKER}, which ignore the job's driver: {found:#?}"
    );
}

/// The scan finds an unqualified make and passes a qualified one and a comment.
#[test]
fn the_scan_finds_an_unqualified_make_alone() {
    let text = "let a = (Instance::new(&[]))\n\
                let b = ash::khr::surface::Instance::new(entry, raw);\n\
                // Instance::new(&[]) in prose\n\
                let c = Instance::new(&[]).expect(\"x\"); // Instance::new\n";
    assert_eq!(
        unqualified_makes(text),
        [
            "1: let a = (Instance::new(&[]))",
            "4: let c = Instance::new(&[]).expect(\"x\"); // Instance::new",
        ]
    );
}
