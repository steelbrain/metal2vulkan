//! One path for every device: the product sources name no vendor, device or driver identity
//! outside the driver-bug table's rows, read no environment variable and declare no policy type.
//! Differences between devices come only from Vulkan's feature, property, format, limit and
//! memory-type queries.
//!
//! The check reads every product source file of this crate and of the translator's two crates,
//! `metal2vulkan` and `metal2vulkan-air`, with line comments removed, so prose may still name what
//! the code must not do. This crate's tests are its `src/tests/`; the translator's are its `tests`
//! directories, its `tests.rs` and `*_tests.rs` files, the modules it declares under
//! `#[cfg(test)]`, and its inline `#[cfg(test)]` modules. A line [`ALLOWED`] lists may hold what
//! the scan finds on it, and no other line may: the device type where unified memory is decided,
//! the stage cache's key, a replay's identity, the driver-bug table's row type and lookup, the
//! translator's `DeviceDescription` and the two readers that fill it, Vulkan's enums mirrored, the
//! registry of the translator's environment variables, the command line's device file, and numbers
//! of a table or a grammar that equal a vendor's ID.
//!
//! One file, the driver-bug table ([`DRIVER_BUGS`]; AGENTS.md, "Driver-bug rows"), may also hold
//! what the scan finds, inside its complete rows alone. It is made with its first row. A row that
//! lacks a field, or whose field is not of its form, is a finding, as is what the scan finds in
//! that file outside a complete row on a line [`ALLOWED`] does not list.
//!
//! A scan cannot see all that rule 2 forbids, and review covers the rest: a policy switch spelled
//! as a `bool` field, a constant or a `cfg(feature)` gate reads like any other code, and a `//`
//! inside a string literal ends the part of its line the scan reads.

use std::path::{Path, PathBuf};

use crate::tests::{crate_dir, product_sources};

/// Identifiers that only an identity-keyed branch needs: Vulkan's vendor, device and driver
/// identity fields, their accessors, and the structures and enums that carry the identity.
const IDENTITY_NAMES: &[&str] = &[
    "vendor_id",
    "vendorID",
    "device_id",
    "deviceID",
    "driver_id",
    "driverID",
    "DriverId",
    "driver_name",
    "driverName",
    "driver_info",
    "driverInfo",
    "device_name",
    "deviceName",
    "driver_version",
    "driverVersion",
    "conformance_version",
    "conformanceVersion",
    "device_uuid",
    "deviceUUID",
    "driver_uuid",
    "driverUUID",
    "pipeline_cache_uuid",
    "pipelineCacheUUID",
    "device_name_as_c_str",
    "driver_name_as_c_str",
    "driver_info_as_c_str",
    "VendorId",
    "PhysicalDeviceDriverProperties",
    "PhysicalDeviceDriverPropertiesKHR",
    "PhysicalDeviceIDProperties",
    "PhysicalDeviceIDPropertiesKHR",
];

/// PCI and Khronos vendor IDs of GPU makers, as hex literals (lower case, no separators).
const VENDOR_LITERALS: &[&str] = &[
    "0x1002", "0x10de", "0x8086", "0x106b", "0x13b5", "0x5143", "0x1010", "0x14e4", "0x10005",
];

/// [`VENDOR_LITERALS`] in decimal, in the same order.
const VENDOR_DECIMALS: &[&str] = &[
    "4098", "4318", "32902", "4203", "5045", "20803", "4112", "5348", "65541",
];

/// What reading the environment looks like in source.
const ENVIRONMENT_READS: &[&str] = &["env::var", "var_os(", "option_env!", "std::env", "getenv"];

/// The device type's names. Rule 2 lets it decide unified memory alone, so only the lines
/// [`ALLOWED`] lists for it read it.
const DEVICE_TYPE: &[&str] = &["device_type", "deviceType"];

/// The lines that may hold what the scan finds on them, each by its crate's path and its text
/// with the comment removed and trimmed.
const ALLOWED: &[(&str, &str)] = &[
    // Unified memory, decided by Vulkan's device type alone (rule 2).
    (
        "metal2vulkan-runtime/src/device.rs",
        "properties.properties.device_type,",
    ),
    // The stage cache's key: a stage kept on disk is read back only on the device and driver that
    // made it, as a Vulkan pipeline cache's header keeps its data to them.
    (
        "metal2vulkan-runtime/src/stage.rs",
        "let mut ids = vk::PhysicalDeviceIDProperties::default();",
    ),
    (
        "metal2vulkan-runtime/src/stage.rs",
        "[ids.device_uuid, ids.driver_uuid]",
    ),
    // A replay's identity: a block's capture is taken again only on the device and driver that made
    // it, compared with this device's own and with nothing else.
    (
        "metal2vulkan-runtime/src/replay.rs",
        "bytes.extend([of.vendor_id, of.device_id].map(u32::to_le_bytes).concat());",
    ),
    (
        "metal2vulkan-runtime/src/replay.rs",
        "bytes.extend(of.driver_version.to_le_bytes());",
    ),
    // The driver-bug table's row type and its lookup, which read the driver's ID and version for
    // the table's rows alone.
    ("metal2vulkan-runtime/src/driver_bugs.rs", "driver: vk::DriverId,"),
    (
        "metal2vulkan-runtime/src/driver_bugs.rs",
        "pub(crate) fn applying_to(driver: vk::DriverId, version: u32) -> Vec<DriverBug> {",
    ),
    (
        "metal2vulkan-runtime/src/driver_bugs.rs",
        "let mut bugs = applying_to(vulkan12.driver_id, properties.driver_version);",
    ),
    // The measured-clean exception table, whose entries read one card's driver, device and
    // version (the GTX 1050 Ti at 581.57 so far).
    (
        "metal2vulkan-runtime/src/driver_bugs.rs",
        "pub(crate) driver: vk::DriverId,",
    ),
    (
        "metal2vulkan-runtime/src/driver_bugs.rs",
        "driver: vk::DriverId::NVIDIA_PROPRIETARY,",
    ),
    (
        "metal2vulkan-runtime/src/driver_bugs.rs",
        "fn measured_clean(bug: DriverBug, driver: vk::DriverId, device: u32, version: u32) -> bool {",
    ),
    ("metal2vulkan-runtime/src/driver_bugs.rs", "vulkan12.driver_id,"),
    ("metal2vulkan-runtime/src/driver_bugs.rs", "properties.device_id,"),
    ("metal2vulkan-runtime/src/driver_bugs.rs", "properties.driver_version,"),
    // The translator's `DeviceDescription`, which carries the identity for reports; nothing that
    // derives reads it (`from_queries_derives_one_profile_whatever_the_identity`).
    (
        "metal2vulkan/src/device/description.rs",
        "pub driver_id: Option<vk::DriverId>,",
    ),
    ("metal2vulkan/src/device/description.rs", "pub driver_version: u32,"),
    ("metal2vulkan/src/device/description.rs", "pub vendor_id: u32,"),
    ("metal2vulkan/src/device/description.rs", "pub device_id: u32,"),
    ("metal2vulkan/src/device/description.rs", "pub device_name: String,"),
    (
        "metal2vulkan/src/device/description.rs",
        "pub device_type: Option<vk::PhysicalDeviceType>,",
    ),
    ("metal2vulkan/src/device/description.rs", "driver_id: None,"),
    ("metal2vulkan/src/device/description.rs", "driver_version: 0,"),
    ("metal2vulkan/src/device/description.rs", "vendor_id: 0,"),
    ("metal2vulkan/src/device/description.rs", "device_id: 0,"),
    ("metal2vulkan/src/device/description.rs", "device_name: String::new(),"),
    ("metal2vulkan/src/device/description.rs", "device_type: None,"),
    // Its two readers: the Vulkan queries and a Khronos profile document.
    (
        "metal2vulkan/src/ash_interop/query.rs",
        "desc.driver_version = props.driver_version;",
    ),
    (
        "metal2vulkan/src/ash_interop/query.rs",
        "desc.vendor_id = props.vendor_id;",
    ),
    (
        "metal2vulkan/src/ash_interop/query.rs",
        "desc.device_id = props.device_id;",
    ),
    ("metal2vulkan/src/ash_interop/query.rs", "desc.device_name = props"),
    ("metal2vulkan/src/ash_interop/query.rs", ".device_name_as_c_str()"),
    (
        "metal2vulkan/src/ash_interop/query.rs",
        "desc.device_type = Some(props.device_type.into());",
    ),
    (
        "metal2vulkan/src/ash_interop/query.rs",
        "desc.driver_id = Some(properties.v12.driver_id.into());",
    ),
    (
        "metal2vulkan/src/device/khronos.rs",
        "desc.driver_id = p.enum_value(\"driverID\", vk::DriverId::from_name)?;",
    ),
    (
        "metal2vulkan/src/device/khronos.rs",
        "desc.driver_version = p.u32(\"driverVersion\")?;",
    ),
    (
        "metal2vulkan/src/device/khronos.rs",
        "desc.vendor_id = p.u32(\"vendorID\")?;",
    ),
    (
        "metal2vulkan/src/device/khronos.rs",
        "desc.device_id = p.u32(\"deviceID\")?;",
    ),
    (
        "metal2vulkan/src/device/khronos.rs",
        "desc.device_name = p.string(\"deviceName\");",
    ),
    (
        "metal2vulkan/src/device/khronos.rs",
        "desc.device_type = p.enum_value(\"deviceType\", vk::PhysicalDeviceType::from_name)?;",
    ),
    // Vulkan's driver enum, mirrored and converted.
    (
        "metal2vulkan/src/vk/generated.rs",
        "DriverId(i32) = \"VkDriverId\" {",
    ),
    ("metal2vulkan/src/ash_interop/convert.rs", "DriverId,"),
    // The registry of the `METAL2VULKAN_*` variables: tool paths, operational settings and
    // diagnostics, never a translation's branch.
    (
        "metal2vulkan/src/env_vars.rs",
        "std::env::var_os(\"METAL2VULKAN_REPRO_DIR\")",
    ),
    ("metal2vulkan/src/env_vars.rs", "std::env::var_os(format!("),
    // The command line's device file: its name in a repro bundle, not the device's.
    (
        "metal2vulkan/src/main.rs",
        "let (device_name, device_options, device_bytes) = self.device_file.bundled();",
    ),
    (
        "metal2vulkan/src/main.rs",
        ".file(device_name, device_bytes.to_vec())",
    ),
    // Numbers that equal a vendor's ID: the sRGB curve's table and SPIR-V's grammar.
    (
        "metal2vulkan/src/metal/format/extended_srgb.rs",
        "4169, 4193, 4218, 4243, 4268, 4293, 4318, 4343, 4369, 4394, 4419, 4445, 4471, 4496, 4522, 4548,",
    ),
    (
        "metal2vulkan/src/spv.rs",
        "HitObjectGetShaderBindingTableRecordIndexEXT = 5348,",
    ),
    (
        "metal2vulkan/src/spv.rs",
        "5348 => Self::HitObjectGetShaderBindingTableRecordIndexEXT,",
    ),
    ("metal2vulkan/src/spv.rs", "PhysicalStorageBuffer64 = 5348,"),
];

/// The driver-bug table's file (AGENTS.md, "Driver-bug rows"), the one place a row may key on a
/// driver's identity. It is made with its first row. Each row is a `DriverBug {` literal whose
/// lines name the driver's ID (`driver: vk::DriverId::...`), the range of driver versions with the
/// bug (`versions: first..fixed`, ending below the fixed driver, or `versions: first..`, open,
/// while no fixed driver exists), the minimal repro (`repro`: its path in this repository, relative
/// to the workspace's root, or its https reference), where it was filed upstream the report's https
/// reference (`report: "https://..."`, optional) and, where the range is closed, the test of this
/// crate that holds that the row applies inside its range and not at the fixed version
/// (`dies: "name"`). An open row names no such test.
const DRIVER_BUGS: &str = "metal2vulkan-runtime/src/driver_bugs.rs";

/// One finding: the file, the 1-based line and what it named.
#[derive(Debug, PartialEq, Eq)]
struct Finding {
    file: String,
    line: usize,
    /// The line with its comment removed, trimmed.
    text: String,
    what: String,
}

/// The findings in one source text. `file` only labels them.
fn scan(file: &str, text: &str) -> Vec<Finding> {
    let mut findings = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let code = raw.split("//").next().unwrap_or("");
        let mut found = |what: String| {
            findings.push(Finding {
                file: file.to_string(),
                line: index + 1,
                text: code.trim().to_string(),
                what,
            })
        };
        for token in code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if token.is_empty() {
                continue;
            }
            if IDENTITY_NAMES.contains(&token) || token.starts_with("VK_VENDOR_ID") {
                found(format!("identity name `{token}`"));
            }
            let hex = token.to_ascii_lowercase().replace('_', "");
            if let Some(stem) = VENDOR_LITERALS
                .iter()
                .chain(VENDOR_DECIMALS)
                .find(|vendor| hex == **vendor || hex.strip_prefix(**vendor).is_some_and(is_suffix))
            {
                found(format!("vendor literal `{stem}`"));
            }
            if DEVICE_TYPE.contains(&token) {
                found(format!("device type `{token}`"));
            }
        }
        for read in ENVIRONMENT_READS {
            if code.contains(read) {
                found(format!("environment read `{read}`"));
            }
        }
        let words: Vec<&str> = code.split_whitespace().collect();
        for pair in words.windows(2) {
            if (pair[0] == "struct" || pair[0] == "enum") && pair[1].contains("Policy") {
                found(format!("policy type `{}`", pair[1]));
            }
        }
    }
    findings
}

/// What the scan of `sources`, each a label and its text, finds that nothing allows, and each
/// fault of a driver-bug row: a finding on a line [`ALLOWED`] lists, or inside a complete row of
/// [`DRIVER_BUGS`], is allowed.
fn stray(sources: &[(String, String)]) -> Vec<Finding> {
    let mut stray = Vec::new();
    for (label, text) in sources {
        let rows = match label.as_str() {
            DRIVER_BUGS => driver_bug_rows(text),
            _ => Vec::new(),
        };
        for row in &rows {
            stray.extend(row.faults.iter().map(|fault| Finding {
                file: label.clone(),
                line: *row.lines.start(),
                text: "DriverBug {".to_string(),
                what: fault.clone(),
            }));
        }
        stray.extend(scan(label, text).into_iter().filter(|f| {
            !ALLOWED.contains(&(f.file.as_str(), f.text.as_str()))
                && !rows
                    .iter()
                    .any(|row| row.faults.is_empty() && row.lines.contains(&f.line))
        }));
    }
    stray
}

/// One row of the driver-bug table: its 1-based lines, from `DriverBug {` to its closing brace, and
/// its faults, none where it is complete.
struct Row {
    lines: std::ops::RangeInclusive<usize>,
    faults: Vec<String>,
}

/// The rows of the driver-bug table's `text`, each checked for the fields [`DRIVER_BUGS`] names,
/// each on a line of its own in its form.
fn driver_bug_rows(text: &str) -> Vec<Row> {
    // Trimmed whole: a row's `repro` holds `//`, which the scan's comment removal would cut.
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let mut rows = Vec::new();
    let mut at = 0;
    while at < lines.len() {
        if lines[at] != "DriverBug {" {
            at += 1;
            continue;
        }
        let end = (at..lines.len())
            .find(|&line| matches!(lines[line], "}," | "}"))
            .unwrap_or(lines.len() - 1);
        let field = |name: &str| {
            lines[at..=end].iter().find_map(|line| {
                line.strip_prefix(name)?
                    .strip_prefix(": ")?
                    .strip_suffix(',')
            })
        };
        let quoted = |value: &str| {
            value
                .strip_prefix('"')?
                .strip_suffix('"')
                .map(str::to_string)
        };
        let mut faults = Vec::new();
        let driver = field("driver").and_then(|value| value.strip_prefix("vk::DriverId::"));
        if driver.is_none_or(str::is_empty) {
            faults.push("driver-bug row lacks `driver`".to_string());
        }
        // Whether the range is open (no fixed version), where it is a range.
        let open = match field("versions") {
            None => {
                faults.push("driver-bug row lacks `versions`".to_string());
                None
            }
            Some(versions) => match versions.split_once("..") {
                Some((first, fixed)) if !first.trim().is_empty() => Some(fixed.trim().is_empty()),
                _ => {
                    faults.push(
                        "driver-bug row's `versions` is no range of driver versions".to_string(),
                    );
                    None
                }
            },
        };
        match field("repro") {
            None => faults.push("driver-bug row lacks `repro`".to_string()),
            Some(repro) => {
                if !quoted(repro).is_some_and(|r| is_https(&r) || is_in_the_tree(&r)) {
                    faults.push(
                        "driver-bug row's `repro` is neither an https reference nor a path in \
                         this repository"
                            .to_string(),
                    );
                }
            }
        }
        if let Some(report) = field("report") {
            if !quoted(report).is_some_and(|r| is_https(&r)) {
                faults.push("driver-bug row's `report` is no https reference".to_string());
            }
        }
        match (field("dies"), open) {
            (None, Some(true)) => {}
            (None, _) => faults.push("driver-bug row lacks `dies`".to_string()),
            (Some(_), Some(true)) => faults.push(
                "driver-bug row's `dies` has no fixed version: its range is open".to_string(),
            ),
            (Some(dies), _) => {
                if !quoted(dies).is_some_and(|name| is_a_test_of_this_crate(&name)) {
                    faults.push("driver-bug row's `dies` names no test of this crate".to_string());
                }
            }
        }
        rows.push(Row {
            lines: at + 1..=end + 1,
            faults,
        });
        at = end + 1;
    }
    rows
}

/// Whether `reference` is an https reference: `https://` and something after it.
fn is_https(reference: &str) -> bool {
    reference.len() > "https://".len() && reference.starts_with("https://")
}

/// Whether `path` names a file or directory of this repository, relative to the workspace's root:
/// no root, no prefix and no `..`, and it exists.
fn is_in_the_tree(path: &str) -> bool {
    let relative = Path::new(path);
    let root = crate_dir().join("..").join("..");
    !path.is_empty()
        && (relative.components()).all(|part| matches!(part, std::path::Component::Normal(_)))
        && root.join(relative).exists()
}

/// Whether a file under this crate's `src/tests/` declares `fn name()` under `#[test]`.
fn is_a_test_of_this_crate(name: &str) -> bool {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir)
            .unwrap_or_else(|error| panic!("reading {}: {error}", dir.display()))
        {
            let path = entry.expect("a directory entry").path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                out.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(&crate_dir().join("src").join("tests"), &mut files);
    let signature = format!("fn {name}()");
    files.iter().any(|path| {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        lines.iter().enumerate().any(|(at, line)| {
            line.starts_with(&signature)
                && lines[..at]
                    .iter()
                    .rev()
                    .take_while(|line| line.starts_with("#[") || line.starts_with("//"))
                    .any(|line| *line == "#[test]")
        })
    })
}

/// Whether `rest`, after a vendor literal, is an integer type suffix (`u32`, `u64`, `i32` ...).
fn is_suffix(rest: &str) -> bool {
    matches!(
        rest,
        "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize"
    )
}

/// The product sources the check reads, each labelled with its crate's directory and its path
/// there: this crate's and the translator's two crates'.
fn sources() -> Vec<(String, String)> {
    let mut sources: Vec<(String, String)> = product_sources()
        .into_iter()
        .map(|(label, text)| (format!("metal2vulkan-runtime/src/{label}"), text))
        .collect();
    for name in ["metal2vulkan", "metal2vulkan-air"] {
        sources.extend(translator_sources(name));
    }
    sources
}

/// The product source files of the translator's crate `name`, each labelled `<name>/src/<path>`
/// with its text, in path order: its tests excepted (the module docs), an inline test module's
/// lines left empty so the others keep their numbers.
fn translator_sources(name: &str) -> Vec<(String, String)> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
            .unwrap_or_else(|error| panic!("reading {}: {error}", dir.display()))
            .map(|entry| entry.expect("a directory entry").path())
            .collect();
        entries.sort();
        for path in entries {
            let file = path.file_name().and_then(|f| f.to_str()).unwrap_or("");
            if path.is_dir() {
                if file != "tests" {
                    walk(&path, out);
                }
            } else if file.ends_with(".rs") && file != "tests.rs" && !file.ends_with("_tests.rs") {
                out.push(path);
            }
        }
    }
    let root = crate_dir().join("..").join(name).join("src");
    let mut files = Vec::new();
    walk(&root, &mut files);
    assert!(!files.is_empty(), "no source under {}", root.display());
    let texts: Vec<(PathBuf, String)> = files
        .into_iter()
        .map(|path| {
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
            (path, text)
        })
        .collect();
    let mut test_modules = Vec::new();
    for (path, text) in &texts {
        let file = path.file_name().and_then(|f| f.to_str()).unwrap_or("");
        let dir = match path.parent() {
            Some(parent) if matches!(file, "mod.rs" | "lib.rs" | "main.rs") => parent.to_path_buf(),
            _ => path.with_extension(""),
        };
        for module in test_module_declarations(text) {
            test_modules.push(dir.join(format!("{module}.rs")));
            test_modules.push(dir.join(module));
        }
    }
    texts
        .into_iter()
        .filter(|(path, _)| !test_modules.iter().any(|module| path.starts_with(module)))
        .map(|(path, text)| {
            // Joined with `/` on every host: `Path::display` joins with `\` on Windows, and the
            // labels the tests name and the allowances key on are written with `/`.
            let label = path
                .strip_prefix(&root)
                .unwrap_or(&path)
                .components()
                .map(|part| part.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            (format!("{name}/src/{label}"), without_inline_tests(&text))
        })
        .collect()
}

/// The item an attribute line `at` of `lines` applies to: the first line after it that is no
/// attribute or comment, trimmed, with its visibility removed.
fn item_after<'t>(lines: &[&'t str], at: usize) -> Option<(usize, &'t str)> {
    let (index, line) = lines.iter().enumerate().skip(at + 1).find(|(_, line)| {
        let line = line.trim_start();
        !(line.starts_with("#[") || line.starts_with("//"))
    })?;
    let line: &'t str = line;
    let item = ["pub(crate) ", "pub(super) ", "pub "]
        .into_iter()
        .fold(line.trim(), |item, vis| {
            item.strip_prefix(vis).unwrap_or(item)
        });
    Some((index, item))
}

/// The names of the modules `text` declares out of line under `#[cfg(test)]` (`mod name;`).
fn test_module_declarations(text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    (0..lines.len())
        .filter(|&at| lines[at].trim() == "#[cfg(test)]")
        .filter_map(|at| item_after(&lines, at))
        .filter_map(|(_, item)| {
            item.strip_prefix("mod ")?
                .strip_suffix(';')
                .map(str::to_string)
        })
        .collect()
}

/// `text` with each inline `#[cfg(test)]` module's lines, from the attribute to the module's
/// closing brace at the module's indentation, left empty.
fn without_inline_tests(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut kept: Vec<&str> = lines.clone();
    let mut at = 0;
    while at < lines.len() {
        let inline = match lines[at].trim() {
            "#[cfg(test)]" => item_after(&lines, at),
            _ => None,
        }
        .filter(|(_, item)| item.starts_with("mod ") && item.ends_with('{'));
        let Some((module, _)) = inline else {
            at += 1;
            continue;
        };
        let indent = &lines[module][..lines[module].len() - lines[module].trim_start().len()];
        let end = (module..lines.len())
            .find(|&line| lines[line].strip_prefix(indent) == Some("}"))
            .unwrap_or(lines.len() - 1);
        kept[at..=end].fill("");
        at = end + 1;
    }
    kept.join("\n")
}

#[test]
fn the_product_sources_take_one_path_for_every_device() {
    let sources = sources();
    let findings: Vec<Finding> = sources
        .iter()
        .flat_map(|(label, text)| scan(label, text))
        .collect();
    let stray = stray(&sources);
    assert!(
        stray.is_empty(),
        "product code must decide by Vulkan queries alone, a complete driver-bug row excepted \
         (AGENTS.md, rule 2 and \"Driver-bug rows\"): {stray:#?}"
    );
    for (file, text) in ALLOWED {
        assert!(
            findings.iter().any(|f| f.file == *file && f.text == *text),
            "{file}: `{text}` holds nothing the scan finds, so ALLOWED need not list it"
        );
    }
}

/// A complete row of the driver-bug table, in its file, is the one identity key the scan allows: a
/// closed range with its test, or an open range with none, its repro an https reference or a path
/// in this repository, with or without an https report. The same row in another file is stray,
/// and so is a row that lacks a field or whose field is not of its form, with the row's fault
/// named, as is an identity name in the table's file outside a row. A repro that is empty, names
/// no file of this repository, or is neither a path nor an https reference is such a fault.
#[test]
fn a_driver_bug_row_is_the_one_identity_key() {
    let table = |fields: &[&str]| {
        let lines: String = fields.iter().map(|f| format!("        {f}\n")).collect();
        format!("const ROWS: &[DriverBug] = &[\n    DriverBug {{\n{lines}    }},\n];\n")
    };
    let stray_in = |file: &str, text: String| stray(&[(file.to_string(), text)]);
    const NO_REPRO: &str =
        "driver-bug row's `repro` is neither an https reference nor a path in this repository";
    let complete = [
        "driver: vk::DriverId::MESA_RADV,",
        "versions: 0x0060_0000..0x0061_0000,",
        "repro: \"https://example.org/issues/1\",",
        "dies: \"the_scan_finds_each_forbidden_form\",",
    ];
    assert_eq!(stray_in(DRIVER_BUGS, table(&complete)), Vec::new());
    let open = [complete[0], "versions: 0x0060_0000..,", complete[2]];
    assert_eq!(stray_in(DRIVER_BUGS, table(&open)), Vec::new());
    let in_tree = "repro: \"crates/metal2vulkan-runtime/README.md\",";
    let open_in_tree = [open[0], open[1], in_tree];
    assert_eq!(stray_in(DRIVER_BUGS, table(&open_in_tree)), Vec::new());
    let reported = [
        open[0],
        open[1],
        in_tree,
        "report: \"https://example.org/issues/1\",",
    ];
    assert_eq!(stray_in(DRIVER_BUGS, table(&reported)), Vec::new());
    for report in ["report: \"\",", "report: \"http://example.org/issues/1\","] {
        let fields = [open[0], open[1], in_tree, report];
        let found = stray_in(DRIVER_BUGS, table(&fields));
        assert!(
            found
                .iter()
                .any(|f| f.what == "driver-bug row's `report` is no https reference"),
            "`{report}` should be a fault: {found:?}"
        );
    }
    let open_with_test = [open[0], open[1], open[2], complete[3]];
    let found = stray_in(DRIVER_BUGS, table(&open_with_test));
    assert!(
        found
            .iter()
            .any(|f| f.what == "driver-bug row's `dies` has no fixed version: its range is open"),
        "an open row names no test that it dies: {found:?}"
    );
    let elsewhere = stray_in("metal2vulkan-runtime/src/device.rs", table(&complete));
    assert!(
        elsewhere
            .iter()
            .any(|f| f.what == "identity name `DriverId`"),
        "a row outside the table's file is stray: {elsewhere:?}"
    );
    let faults = [
        (0, "", "driver-bug row lacks `driver`"),
        (1, "", "driver-bug row lacks `versions`"),
        (2, "", "driver-bug row lacks `repro`"),
        (3, "", "driver-bug row lacks `dies`"),
        (
            1,
            "versions: 0x0060_0000,",
            "driver-bug row's `versions` is no range of driver versions",
        ),
        (
            1,
            "versions: ..0x0061_0000,",
            "driver-bug row's `versions` is no range of driver versions",
        ),
        (2, "repro: \"\",", NO_REPRO),
        (2, "repro: \"crates/no-such-crate/repro.rs\",", NO_REPRO),
        (2, "repro: \"see the report\",", NO_REPRO),
        (2, "repro: \"http://example.org/issues/1\",", NO_REPRO),
        (2, "repro: \"https://\",", NO_REPRO),
        (2, "repro: \"crates/../README.md\",", NO_REPRO),
        (2, "repro: \"/etc/hosts\",", NO_REPRO),
        (2, "repro: crates/metal2vulkan-runtime/README.md,", NO_REPRO),
        (
            3,
            "dies: \"no_such_test\",",
            "driver-bug row's `dies` names no test of this crate",
        ),
    ];
    for (field, line, fault) in faults {
        let mut fields: Vec<&str> = complete.to_vec();
        if line.is_empty() {
            fields.remove(field);
        } else {
            fields[field] = line;
        }
        let found = stray_in(DRIVER_BUGS, table(&fields));
        assert!(
            found.iter().any(|f| f.what == fault),
            "`{line}` in place of `{}` should report {fault}, reported {found:?}",
            complete[field]
        );
        assert!(
            field == 0 || found.iter().any(|f| f.what == "identity name `DriverId`"),
            "an incomplete row's driver is stray: {found:?}"
        );
    }
    let outside = stray_in(DRIVER_BUGS, "let id = props.driver_id;\n".to_string());
    assert!(
        outside
            .iter()
            .any(|f| f.what == "identity name `driver_id`"),
        "an identity name outside a row is stray: {outside:?}"
    );
}

/// The scan reads the translator's product files, and none of its tests: not a `tests`
/// directory, a `tests.rs` or `*_tests.rs` file, a module declared under `#[cfg(test)]`, or an
/// inline `#[cfg(test)]` module.
#[test]
fn the_scan_reads_the_translators_product_sources_alone() {
    let sources = sources();
    let read = |label: &str| sources.iter().find(|(l, _)| l == label);
    for label in [
        "metal2vulkan/src/device/description.rs",
        "metal2vulkan/src/pipeline/compile/numbered.rs",
        "metal2vulkan-air/src/intrinsics/mod.rs",
    ] {
        assert!(read(label).is_some(), "{label} is read");
    }
    for label in [
        "metal2vulkan/src/pipeline/testing.rs",
        "metal2vulkan/src/spirv_binary/table.rs",
        "metal2vulkan/src/device/tests/from_queries.rs",
        "metal2vulkan-air/src/intrinsics/families_tests.rs",
        "metal2vulkan-air/src/canon/tests.rs",
    ] {
        assert!(read(label).is_none(), "{label} is a test");
    }
    let (_, numbered) = read("metal2vulkan/src/pipeline/compile/numbered.rs").expect("read");
    assert!(
        !numbered.contains("#[cfg(test)]"),
        "its inline test module is left out"
    );
    let text = "\
fn product() {}
#[cfg(test)]
mod tests {
    fn helper() {
        let id = props.vendor_id;
    }
}
#[cfg(test)]
pub(crate) mod testing;
fn after() {}
";
    assert_eq!(
        without_inline_tests(text),
        "fn product() {}\n\n\n\n\n\n\n#[cfg(test)]\npub(crate) mod testing;\nfn after() {}"
    );
    assert_eq!(test_module_declarations(text), ["testing"]);
}

#[test]
fn the_scan_finds_each_forbidden_form() {
    let cases = [
        (
            "if properties.vendor_id == 4098 {",
            "identity name `vendor_id`",
        ),
        ("let id = props.deviceID;", "identity name `deviceID`"),
        ("match driver.driver_id {", "identity name `driver_id`"),
        ("vk::DriverId::MESA_RADV", "identity name `DriverId`"),
        ("const AMD: u32 = 0x1002;", "vendor literal `0x1002`"),
        ("if vendor == 0x10DEu32 {", "vendor literal `0x10de`"),
        ("let intel = 0x80_86;", "vendor literal `0x8086`"),
        (
            "let x = std::env::var(\"X\");",
            "environment read `env::var`",
        ),
        ("pub enum SubmitPolicy {", "policy type `SubmitPolicy`"),
        ("VK_VENDOR_ID_MESA", "identity name `VK_VENDOR_ID_MESA`"),
        (
            "if props.driver_version > 3 {",
            "identity name `driver_version`",
        ),
        (
            "let c = v12.conformance_version;",
            "identity name `conformance_version`",
        ),
        ("let u = ids.driver_uuid;", "identity name `driver_uuid`"),
        (
            "let u = props.pipeline_cache_uuid;",
            "identity name `pipeline_cache_uuid`",
        ),
        (
            "let ids = vk::PhysicalDeviceIDProperties::default();",
            "identity name `PhysicalDeviceIDProperties`",
        ),
        (
            "let name = props.device_name_as_c_str();",
            "identity name `device_name_as_c_str`",
        ),
        (
            "let name = floor.vulkan12.driver_name_as_c_str();",
            "identity name `driver_name_as_c_str`",
        ),
        ("if v == vk::VendorId::MESA {", "identity name `VendorId`"),
        ("if vendor == 4318 {", "vendor literal `4318`"),
        ("const INTEL: u32 = 32_902u32;", "vendor literal `32902`"),
        (
            "let p = unsafe { libc::getenv(name) };",
            "environment read `getenv`",
        ),
        (
            "if props.device_type == T::DISCRETE_GPU {",
            "device type `device_type`",
        ),
    ];
    for (line, expected) in cases {
        let findings = scan("case.rs", line);
        assert!(
            findings.iter().any(|finding| finding.what == expected),
            "`{line}` should report {expected}, reported {findings:?}"
        );
    }
}

#[test]
fn the_scan_passes_prose_and_unrelated_numbers() {
    let text = "\
// No vendor_id, no 0x1002 and no env::var in a line comment.
let limit = properties.limits.max_push_constants_size;
let mask = 0x10020u32;
let count = 0x8;
";
    assert_eq!(scan("case.rs", text), Vec::new());
}
