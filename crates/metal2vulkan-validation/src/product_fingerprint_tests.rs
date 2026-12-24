//! What the product's source fingerprints leave out is compiled in tests alone.

use crate::product_fingerprint::{crate_sources, is_test};

/// The names of the modules `text` declares in a file of their own or in place, each with the
/// attributes above it.
fn modules(text: &str) -> Vec<(&str, String)> {
    let mut attributes = String::new();
    let mut found = Vec::new();
    for line in text.lines().map(str::trim) {
        let item = (line.strip_prefix("pub(crate) "))
            .or_else(|| line.strip_prefix("pub(super) "))
            .or_else(|| line.strip_prefix("pub "))
            .unwrap_or(line);
        if let Some(name) = item.strip_prefix("mod ") {
            let name = name.trim_end_matches([';', '{', ' ', '}']);
            found.push((name, attributes.clone()));
            attributes.clear();
        } else if line.starts_with('#') || !attributes.is_empty() && !line.ends_with([';', '{']) {
            // An attribute, or the next line of one.
            attributes.push_str(line);
        } else if !line.starts_with("//") {
            attributes.clear();
        }
    }
    found
}

/// A file the fingerprints leave out by its name ([`is_test`]) joins its crate only under
/// `cfg(test)`: every module of such a name, or read from a file of one, is declared so. One that
/// is not would be product code no cache key follows.
#[test]
fn a_file_named_as_a_test_is_compiled_in_tests_alone() {
    let crates = metal2vulkan_devtools::workspace_dir().join("crates");
    let mut declared = 0;
    for name in ["metal2vulkan", "metal2vulkan-air", "metal2vulkan-runtime"] {
        for file in crate_sources(&crates.join(name)) {
            if file.extension().is_none_or(|extension| extension != "rs") {
                continue;
            }
            let text = std::fs::read_to_string(&file).unwrap();
            for (module, attributes) in modules(&text) {
                let path = (attributes.split_once("path = \"")).map_or("", |(_, path)| path);
                let path = path.split('"').next().unwrap_or("");
                if !is_test(&format!("{module}.rs")) && !path.split('/').any(is_test) {
                    continue;
                }
                declared += 1;
                assert!(
                    attributes.contains("#[cfg(test)]") || attributes.contains("#[cfg(all(test"),
                    "{}: mod {module} is no test by its cfg: {attributes}",
                    file.display()
                );
            }
        }
    }
    assert!(declared > 50, "{declared} test modules found");
}
