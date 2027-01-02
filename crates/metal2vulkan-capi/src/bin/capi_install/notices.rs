//! `THIRD-PARTY-NOTICES`: whose work is in the library beside ours, and its terms.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::build::{cargo_of_the_library, output, rustc, Built};
use crate::{Asked, Words};

/// Of the standard library, which the toolchain holds compiled: `scripts/capi-header/std_notices.py`
/// writes it.
const STD: &str = include_str!("std-notices.txt");

/// The crates of the toolchain's standard library that are Rust's own, under the first lines of
/// [`STD`], and those a library like ours never links: of the test harness and of compiler plugins.
const OWN: [&str; 18] = [
    "alloc",
    "compiler_builtins",
    "core",
    "getopts",
    "panic_abort",
    "panic_unwind",
    "proc_macro",
    "profiler_builtins",
    "rustc_literal_escaper",
    "rustc_std_workspace_alloc",
    "rustc_std_workspace_core",
    "rustc_std_workspace_std",
    "std",
    "std_detect",
    "sysroot",
    "test",
    "unwind",
    "windows_link",
];

/// The licenses a dependency may be taken under, those a program under either of ours may hold, in
/// the order they are taken in.
const LICENSES: [&str; 10] = [
    "MIT",
    "ISC",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "0BSD",
    "Zlib",
    "Unlicense",
    "CC0-1.0",
    "Unicode-3.0",
    "Apache-2.0 WITH LLVM-exception",
];

/// The licenses an SPDX expression is taken under: of each `OR` the first of [`LICENSES`], of an `AND`
/// both. `None` where there is no way.
pub fn taken(expression: &str) -> Option<Vec<&'static str>> {
    let expression = expression.trim();
    for (word, both) in [(" AND ", true), (" OR ", false), ("/", false)] {
        let parts = outside(expression, word);
        if parts.len() > 1 {
            let mut ways: Vec<_> = parts.iter().map(|part| taken(part)).collect();
            if both {
                return Some(ways.into_iter().collect::<Option<Vec<_>>>()?.concat());
            }
            let rank = |way: &Option<Vec<&str>>| {
                let way = way.as_ref()?.first()?;
                LICENSES.iter().position(|license| license == way)
            };
            ways.sort_by_key(|way| rank(way).unwrap_or(usize::MAX));
            return ways.swap_remove(0);
        }
    }
    if let Some(inner) = expression.strip_prefix('(') {
        return taken(inner.strip_suffix(')')?);
    }
    let license = LICENSES.iter().find(|license| **license == expression)?;
    Some(vec![license])
}

/// `expression` cut at each `word` that is in no parentheses.
fn outside<'a>(expression: &'a str, word: &str) -> Vec<&'a str> {
    let (mut parts, mut from, mut depth) = (Vec::new(), 0, 0);
    for (at, c) in expression.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ if depth == 0 && at >= from && expression[at..].starts_with(word) => {
                parts.push(&expression[from..at]);
                from = at + word.len();
            }
            _ => {}
        }
    }
    parts.push(&expression[from..]);
    parts
}

/// A crate of crates.io in the library.
struct Dependency {
    name: String,
    version: String,
    licenses: Vec<&'static str>,
}

/// The crates cargo links into the library.
fn dependencies(asked: &Asked, built: &Built) -> Result<Vec<Dependency>, Words> {
    let mut cargo = cargo_of_the_library(&built.root, "tree");
    cargo
        .args(["--package", "metal2vulkan-capi", "--prefix", "none"])
        .args(["--edges", "normal,no-proc-macro", "--no-dedupe"])
        .args(["--target", &built.target, "--format", "{p}|{l}"])
        .args(&asked.cargo);
    let mut lines: Vec<String> = output(&mut cargo)?.lines().map(str::to_owned).collect();
    lines.sort();
    lines.dedup();
    let mut found = Vec::new();
    // A crate of this repository has its path behind its version.
    for line in lines.iter().filter(|line| !line.contains(" (")) {
        let refused = || format!("cargo tree says {line:?}");
        let (package, expression) = line.split_once('|').ok_or_else(refused)?;
        let (name, version) = package.split_once(" v").ok_or_else(refused)?;
        let licenses = taken(expression)
            .ok_or_else(|| format!("{package} is not under a license we may take: {expression}"))?;
        found.push(Dependency {
            name: name.to_owned(),
            version: version.to_owned(),
            licenses,
        });
    }
    Ok(found)
}

/// Where cargo unpacked the crate's sources.
fn sources(of: &Dependency) -> Result<PathBuf, Words> {
    let home = match std::env::var_os("CARGO_HOME") {
        Some(home) => PathBuf::from(home),
        None => std::env::home_dir()
            .ok_or("no home directory")?
            .join(".cargo"),
    };
    let src = home.join("registry/src");
    let registries = fs::read_dir(&src).map_err(|error| format!("{}: {error}", src.display()))?;
    registries
        .flatten()
        .map(|registry| registry.path().join(format!("{}-{}", of.name, of.version)))
        .find(|dir| dir.is_dir())
        .ok_or_else(|| format!("no sources of {} {}", of.name, of.version))
}

/// The texts the crate's authors ask to be kept: its license of the one taken, and its notices.
fn texts(of: &Dependency, dir: &Path) -> Result<Vec<String>, Words> {
    let files = fs::read_dir(dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    let mut names: Vec<String> = files
        .flatten()
        .map(|file| file.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    let stem = |name: &str| name.split('.').next().unwrap_or(name).to_uppercase();
    let named = |name: &String| {
        of.licenses
            .iter()
            .any(|license| stem(name) == format!("LICENSE-{}", license.to_uppercase()))
    };
    let alone = |name: &String| ["LICENSE", "LICENCE", "COPYING", "NOTICE"].contains(&&*stem(name));
    // A `LICENSE` beside a `LICENSE-MIT` only says that there are two.
    let mut kept: Vec<&String> = names.iter().filter(|name| named(name)).collect();
    if kept.is_empty() {
        kept = names.iter().filter(|name| alone(name)).collect();
    } else {
        kept.extend(names.iter().filter(|name| stem(name) == "NOTICE"));
    }
    if kept.is_empty() {
        return Err(format!("{}: no text of {:?}", dir.display(), of.licenses));
    }
    kept.iter()
        .map(|name| {
            let file = dir.join(name);
            let text = fs::read_to_string(&file);
            text.map(|text| text.replace("\r\n", "\n").trim().to_owned())
                .map_err(|error| format!("{}: {error}", file.display()))
        })
        .collect()
}

/// Refuses a toolchain whose standard library [`STD`] is not of: one that holds a crate it does not
/// name.
fn standard_library(target: &str) -> Result<(), Words> {
    let dir = Path::new(&rustc("sysroot")?)
        .join("lib/rustlib")
        .join(target)
        .join("lib");
    let files = fs::read_dir(&dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    for file in files.flatten() {
        let file = file.file_name().to_string_lossy().into_owned();
        let name = file
            .strip_prefix("lib")
            .and_then(|name| name.strip_suffix(".rlib"));
        // The name, and the hash of its compile.
        let Some((name, _)) = name.and_then(|name| name.rsplit_once('-')) else {
            continue;
        };
        let listed = (STD.lines()).any(|line| {
            let named = line.trim_start().split(' ').next().unwrap_or_default();
            line.starts_with("  ") && named.replace('-', "_") == name
        });
        if !listed && !OWN.contains(&name) {
            return Err(format!(
                "the toolchain's standard library holds {name}, which the notices do not name: run \
                 scripts/capi-header/std_notices.py"
            ));
        }
    }
    Ok(())
}

/// The file's text.
pub fn notices(asked: &Asked, built: &Built) -> Result<String, Words> {
    standard_library(&built.target)?;
    let dependencies = dependencies(asked, built)?;
    let mut text = String::from(
        "metal2vulkan is GPL-2.0-or-later OR LGPL-3.0-or-later (LICENSE). Its libraries hold the \
         works\nbelow beside its own, each under the license named, whose text and copyright \
         notices follow.\n\n",
    );
    let mut by_text: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for of in &dependencies {
        let licenses = of.licenses.join(" AND ");
        text += &format!("  {} {}: {licenses}\n", of.name, of.version);
        for notice in texts(of, &sources(of)?)? {
            by_text.entry(notice).or_default().push(&of.name);
        }
    }
    let rule = "-".repeat(80);
    for (notice, names) in by_text {
        text += &format!("\n{rule}\n{}:\n\n{notice}\n", names.join(", "));
    }
    Ok(format!("{text}\n{}\n{STD}", "=".repeat(80)))
}

#[cfg(test)]
mod tests {
    use super::{taken, STD};

    #[test]
    fn a_license_is_taken_where_our_own_allow_it() {
        let taken = |expression| taken(expression).map(|licenses| licenses.join("+"));
        for (expression, licenses) in [
            ("MIT", Some("MIT")),
            ("Apache-2.0 OR MIT", Some("MIT")),
            ("MIT/Apache-2.0", Some("MIT")),
            ("Unlicense OR MIT", Some("MIT")),
            (
                "(MIT OR Apache-2.0) AND Unicode-3.0",
                Some("MIT+Unicode-3.0"),
            ),
            ("ISC", Some("ISC")),
            ("Apache-2.0", None),
            ("GPL-3.0-only", None),
            ("LGPL-3.0-only OR Apache-2.0", None),
            ("MIT AND Apache-2.0", None),
            (
                "Apache-2.0 WITH LLVM-exception OR Apache-2.0",
                Some("Apache-2.0 WITH LLVM-exception"),
            ),
        ] {
            assert_eq!(taken(expression).as_deref(), licenses, "{expression}");
        }
    }

    /// The committed notices are of the toolchain the tree builds with, and each crate's license is
    /// one we may take.
    #[test]
    fn the_standard_library_s_notices_are_of_this_toolchain() {
        let root = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
        let toolchain = std::fs::read_to_string(root.join("../../rust-toolchain.toml")).unwrap();
        let channel = (toolchain.lines())
            .find_map(|line| line.strip_prefix("channel = "))
            .unwrap()
            .trim_matches('"');
        let first = STD.lines().next().unwrap();
        assert_eq!(first, format!("Rust's standard library, {channel}:"));
        let crates: Vec<_> = (STD.lines().skip(2))
            .take_while(|line| !line.is_empty())
            .collect();
        assert!(crates.len() > 10, "{crates:?}");
        for line in crates {
            let (_, license) = line.rsplit_once(": ").unwrap();
            assert!(taken(license).is_some(), "{line}");
        }
    }
}
