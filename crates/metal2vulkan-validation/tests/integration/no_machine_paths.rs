//! No committed file names a folder of the machine that made it. A compiler writes the path of the
//! source it was given into the module, and a tool the paths it was run with, so a dump committed
//! as it came says whose machine it was and where its files lie. The check reads every file of the
//! tree whole, whatever its kind, as a path is as public in a fixture as in a source. It walks the
//! tree rather than asking `git`, so it holds in a tree without git.

use memchr::memmem;
use std::fs;
use std::path::{Path, PathBuf};

/// The directories the walk does not descend into, by their path from the root: what is built, and
/// what is a reader's own and never committed.
const SKIP: [&str; 4] = [
    "crates/metal2vulkan-validation/corpus/local",
    "crates/metal2vulkan-validation/corpus/.transactions",
    "target",
    ".git",
];

/// The user a test writes a home folder of where the path is what it tests.
const NOBODY: &[u8] = b"someone";

/// Every file under `dir`, depth first, but [`SKIP`]'s and those whose name begins with a dot.
fn walk(root: &Path, dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("a directory").map(Result::unwrap) {
        let path = entry.path();
        let relative = path.strip_prefix(root).unwrap().to_string_lossy();
        let kind = entry.file_type().unwrap();
        if kind.is_dir() {
            if !SKIP.contains(&relative.as_ref()) && entry.file_name() != "__pycache__" {
                walk(root, &path, found);
            }
        } else if kind.is_file() && !entry.file_name().to_string_lossy().starts_with('.') {
            found.push(path);
        }
    }
}

/// Where `text` names a user's home folder: past the folder that holds them all, a name that is not
/// [`NOBODY`]'s.
fn home_folders(text: &[u8]) -> Vec<usize> {
    // Built rather than written out, so this file is not itself a hit.
    let folders = ["Users", "home"].map(|folder| format!("/{folder}/"));
    let named = |at: &usize, folder: &str| {
        let user = &text[at + folder.len()..];
        user.first().is_some_and(u8::is_ascii_alphanumeric) && !user.starts_with(NOBODY)
    };
    (folders.iter())
        .flat_map(|folder| {
            memmem::find_iter(text, folder.as_bytes()).filter(move |at| named(at, folder))
        })
        .collect()
}

#[test]
fn a_home_folder_is_a_path_with_a_users_name() {
    let of = |rest: &str| home_folders(format!("\"/{rest}\"").as_bytes()).len();
    assert_eq!(of("Users/ann/k.metal"), 1);
    assert_eq!(of("home/ann"), 1);
    assert_eq!(of("home/someone/.cache"), 0);
    assert_eq!(of("Users/"), 0);
    assert_eq!(of("private/tmp/k.metal"), 0);
}

#[test]
fn no_committed_file_names_a_home_folder() {
    let root =
        fs::canonicalize(metal2vulkan_devtools::workspace_dir()).expect("the repository's root");
    let mut files = Vec::new();
    walk(&root, &root, &mut files);
    assert!(
        files.len() > 5000,
        "the walk read only {} files, so it is looking in the wrong place",
        files.len()
    );
    let mut hits = Vec::new();
    for file in &files {
        let text = fs::read(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        for at in home_folders(&text) {
            let line = 1 + memchr::memchr_iter(b'\n', &text[..at]).count();
            let file = file.strip_prefix(&root).unwrap_or(file);
            hits.push(format!("{}:{line}", file.display()));
        }
    }
    assert!(
        hits.is_empty(),
        "{} lines name a home folder:\n{}",
        hits.len(),
        hits.join("\n")
    );
}
