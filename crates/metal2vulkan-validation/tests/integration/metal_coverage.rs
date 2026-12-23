//! The Metal API coverage map (`scripts/metal-coverage/coverage.tsv`, which writes
//! docs/METAL-COVERAGE.md) names only counterparts that exist.
//!
//! Each row is a public item of the macOS SDK's Metal headers, by name. An implemented row names
//! its counterpart in the runtime (`metal2vulkan-runtime`) or the translator (`metal2vulkan`, with
//! the front end it re-exports): a type (`Type`), a method or associated constant (`Type::name`),
//! or a field (`Type.name`), or several of these, comma-separated. This test looks each up in the
//! published surface, `crates/metal2vulkan/tests/api_signatures.tsv`, which that crate's own test
//! holds to the sources. A renamed or removed counterpart fails here until the table says so. It
//! also holds the table's vocabulary (status, size) and the generated document's totals to the
//! table. `coverage.py --sdk` checks the table's names against the SDK on a Mac.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::PathBuf;

/// The repository root.
fn root() -> PathBuf {
    metal2vulkan_devtools::workspace_dir()
}

/// The table's rows, by column name.
fn rows() -> Vec<BTreeMap<String, String>> {
    let text = fs::read_to_string(root().join("scripts/metal-coverage/coverage.tsv")).unwrap();
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap().split('\t').collect();
    lines
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), head.len(), "a row of another width: {line}");
            head.iter()
                .zip(fields)
                .map(|(h, f)| (h.to_string(), f.to_string()))
                .collect()
        })
        .collect()
}

/// The items `crates` publish, each written as a counterpart names it: `Type`, `Type::name` or
/// `Type.name`.
fn published(crates: &[&str]) -> HashSet<String> {
    let table = root().join("crates/metal2vulkan/tests/api_signatures.tsv");
    let text = fs::read_to_string(table).unwrap();
    let mut items = HashSet::new();
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        let mut fields = line.split('\t');
        let (kind, key) = (fields.next().unwrap(), fields.next().unwrap());
        let segments: Vec<&str> = key.split("::").collect();
        if !crates.contains(&segments[0]) {
            continue;
        }
        // How many of the key's last segments the counterpart's spelling takes.
        let named = match kind {
            "struct" | "enum" | "trait" | "type" | "macro-decl" | "field" => 1,
            "method" | "assoc-const" => 2,
            _ => continue,
        };
        items.insert(segments[segments.len() - named..].join("::"));
    }
    items
}

/// Every implemented row's counterpart is an item its crate publishes, and every row is well
/// formed.
#[test]
fn every_counterpart_the_coverage_map_names_exists() {
    let runtime = published(&["metal2vulkan-runtime"]);
    let translator = published(&["metal2vulkan", "metal2vulkan-air"]);
    let mut missing = Vec::new();
    for row in rows() {
        let what = format!("{} {}", row["container"], row["name"]);
        match row["status"].as_str() {
            "I" => {
                let items = match row["crate"].as_str() {
                    "runtime" => &runtime,
                    "translator" => &translator,
                    other => panic!("{what}: crate {other:?}"),
                };
                let counterpart = row["counterpart"].as_str();
                let found = counterpart.split(", ").all(|piece| items.contains(piece));
                if !found {
                    missing.push(format!("{what}: {} {counterpart}", row["crate"]));
                }
            }
            "M" => assert!(
                ["S", "M", "L", "XL"].contains(&row["size"].as_str()) && !row["group"].is_empty(),
                "{what}: a missing row needs a size and a group"
            ),
            "O" => assert!(!row["note"].is_empty(), "{what}: out of scope says why"),
            other => panic!("{what}: status {other:?}"),
        }
    }
    assert!(
        missing.is_empty(),
        "counterparts the coverage map names that the published surface lacks:\n{}",
        missing.join("\n")
    );
}

/// docs/METAL-COVERAGE.md's totals are the table's (`coverage.py` writes it).
#[test]
fn the_coverage_documents_totals_are_the_tables() {
    let rows = rows();
    let doc = fs::read_to_string(root().join("docs/METAL-COVERAGE.md")).unwrap();
    for (status, name) in [
        ("I", "implemented"),
        ("M", "missing"),
        ("O", "out of scope"),
    ] {
        let count = rows.iter().filter(|r| r["status"] == status).count();
        let line = format!("| {name} | {count} |");
        assert!(
            doc.contains(&line),
            "docs/METAL-COVERAGE.md lacks `{line}`: run scripts/metal-coverage/coverage.py"
        );
    }
    let all = format!("| all | {} |", rows.len());
    assert!(doc.contains(&all), "docs/METAL-COVERAGE.md lacks `{all}`");
}
