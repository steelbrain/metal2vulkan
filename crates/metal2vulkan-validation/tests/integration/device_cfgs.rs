//! Which crates a device build compiles anew. The device cfgs (docs/VALIDATION.md, "Device tests
//! and GPU safety") reach a crate through its profile's rustflags, and `.cargo/config.toml` gives
//! the crates that hold no device test a list of their own, which no cfg reaches. A crate listed
//! there that names a device cfg would lose its device tests in silence, one that is not listed and
//! names none would compile once more for each cfg, and a list that differs from its profile's would
//! compile it differently from the crates beside it.

use std::collections::BTreeMap;
use std::fs;

/// The `rustflags` of `.cargo/config.toml`'s `[profile.<profile>]`, and those of each crate its
/// `[profile.<profile>.package]` names, each as the text of its TOML array.
fn rustflags(config: &str, profile: &str) -> (String, BTreeMap<String, String>) {
    let own = format!("[profile.{profile}]");
    let packages = format!("[profile.{profile}.package]");
    let mut table = "";
    let mut list = None;
    let mut named = BTreeMap::new();
    for line in config.lines().map(str::trim) {
        if line.starts_with('[') {
            table = line;
        } else if table == own {
            if let Some(flags) = line.strip_prefix("rustflags = ") {
                list = Some(flags.to_owned());
            }
        } else if table == packages && !line.is_empty() && !line.starts_with('#') {
            let (name, flags) = line
                .strip_suffix(" }")
                .and_then(|entry| entry.split_once(" = { rustflags = "))
                .unwrap_or_else(|| panic!("{packages}: not a crate's rustflags alone: {line}"));
            named.insert(name.trim_matches('"').to_owned(), flags.to_owned());
        }
    }
    let list = list.unwrap_or_else(|| panic!("{own} has no rustflags"));
    (list, named)
}

#[test]
fn a_device_cfg_reaches_every_crate_that_names_one_and_no_other() {
    let root = metal2vulkan_devtools::workspace_dir();
    let mut without = vec!["*".to_owned()];
    for entry in fs::read_dir(root.join("crates")).unwrap() {
        let dir = entry.unwrap().path();
        let Ok(manifest) = fs::read_to_string(dir.join("Cargo.toml")) else {
            continue;
        };
        // A crate that names a device cfg declares it, or `unexpected_cfgs` fails its lint.
        if !manifest.contains("cfg(m2v_") {
            without.push(dir.file_name().unwrap().to_string_lossy().into_owned());
        }
    }
    without.sort();
    let config = fs::read_to_string(root.join(".cargo/config.toml")).unwrap();
    for profile in ["dev", "release"] {
        let (list, named) = rustflags(&config, profile);
        assert_eq!(
            named.keys().cloned().collect::<Vec<_>>(),
            without,
            ".cargo/config.toml's [profile.{profile}.package] must name \"*\" and the crates \
             whose manifest declares no device cfg, and no other"
        );
        for (name, flags) in named {
            assert_eq!(
                flags, list,
                "{name}'s rustflags differ from [profile.{profile}]'s"
            );
        }
    }
}
