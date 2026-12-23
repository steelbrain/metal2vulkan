//! One payload, one set of allocate flags: every allocation of the runtime that imports a dma-buf
//! or host memory, or that allocates memory exportable as a handle, chains the
//! `VkMemoryAllocateFlagsInfo` that `memory::payload_flags` makes. Vulkan lets one payload be
//! imported many times into one device, each import a distinct `VkDeviceMemory`, and has an
//! implementation fail an import with `VK_ERROR_INVALID_EXTERNAL_HANDLE` where the handle and its
//! payload do not give a valid memory object "when used as allowed according to its allocation
//! parameters". So a payload allocated and imported again, or imported more than once, by one
//! device asks the same parameters each time: a block's import of a dma-buf and a texture's own
//! import of it, a surface's allocation and its planes' and its buffer's imports, take their flags
//! from one place.
//!
//! The check reads every product source file of this crate with line comments removed. A chain is
//! the statement that starts at `vk::MemoryAllocateInfo::default()`, with the later pushes onto
//! the name it binds (`info = info.push_next(&mut x)`) before the next chain; each pushed name is
//! its nearest `let` before the push. A chain that pushes an import of an fd, of host memory or of
//! a Windows handle, or an export, pushes one that `payload_flags()` makes, and every pushed name
//! has its `let`. The one import outside is a Direct3D 11 texture's ([`OUTSIDE`]): its payload is
//! Direct3D 11's, which no other allocation of the runtime makes or imports, and every import of
//! it is made at that one site, with one set of flags.

use crate::tests::product_sources;

/// Where a chain starts.
const CHAIN: &str = "vk::MemoryAllocateInfo::default()";

/// The structures whose push makes an allocation one of a payload that another allocation of the
/// device may make or import: the imports, a lent dma-buf's by its own call too
/// (`crate::import::Lent::info`), and the export.
const PAYLOAD: [&str; 5] = [
    "vk::ImportMemoryFdInfoKHR::",
    "lent.info()",
    "vk::ImportMemoryHostPointerInfoEXT::",
    "vk::ImportMemoryWin32HandleInfoKHR::",
    "vk::ExportMemoryAllocateInfo::",
];

/// What the one place's call looks like.
const ONE_PLACE: &str = "payload_flags()";

/// The chains that push a payload's structure without the one place's flags, each its file and
/// the structure, one chain each: a Direct3D 11 texture's import (the module's docs). It is the
/// exception because nothing else in the runtime allocates or imports a Direct3D 11 texture's
/// memory, so no second allocation of that payload can ask other flags, and the import is bound
/// to an image alone, which needs no device address.
const OUTSIDE: [(&str, &str); 1] = [("d3d11.rs", "vk::ImportMemoryWin32HandleInfoKHR::")];

/// One chain: its line, the payload structures it pushes, whether it pushes the one place's
/// flags, the initializers of what else it pushes, and the names it pushes that no `let` before
/// the push names.
#[derive(Debug, Default, PartialEq, Eq)]
struct Chain {
    line: usize,
    payload: Vec<&'static str>,
    one_place: bool,
    others: Vec<String>,
    unnamed: Vec<String>,
}

/// `text` with each line's `//` comment removed, its lines kept.
fn code(text: &str) -> String {
    let lines: Vec<&str> = (text.lines())
        .map(|line| line.split("//").next().unwrap_or_default())
        .collect();
    lines.join("\n")
}

/// The identifier `text` starts with.
fn ident(text: &str) -> &str {
    let end = text
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(text.len());
    &text[..end]
}

/// The initializer of the nearest `let` of `name` before `at`, its whitespace collapsed.
fn initializer(code: &str, name: &str, at: usize) -> Option<String> {
    let before = &code[..at];
    let start = [format!("let mut {name} ="), format!("let {name} =")]
        .iter()
        .filter_map(|binding| (before.rfind(binding.as_str())).map(|found| found + binding.len()))
        .max()?;
    let end = code[start..]
        .find(';')
        .map_or(code.len(), |end| start + end);
    let words: Vec<&str> = code[start..end].split_whitespace().collect();
    Some(words.join(" "))
}

/// Whether `initializer` is a call of the one place.
fn is_one_place(initializer: &str) -> bool {
    initializer == ONE_PLACE || initializer.ends_with(&format!("::{ONE_PLACE}"))
}

/// The chains of one source text, in order.
fn chains(text: &str) -> Vec<Chain> {
    const PUSH: &str = "push_next(&mut ";
    let code = code(text);
    let starts: Vec<usize> = code.match_indices(CHAIN).map(|(at, _)| at).collect();
    let mut chains = Vec::with_capacity(starts.len());
    for (index, &start) in starts.iter().enumerate() {
        let end = code[start..]
            .find(';')
            .map_or(code.len(), |end| start + end);
        let next = starts
            .get(index + 1)
            .copied()
            .unwrap_or(code.len())
            .max(end);
        let mut pushes: Vec<usize> = (code[start..end].match_indices(PUSH))
            .map(|(at, _)| start + at + PUSH.len())
            .collect();
        // The name the statement binds: what follows `let` after the statement before it.
        let head = code[..start].rfind([';', '{', '}']).map_or(0, |at| at + 1);
        let binding = (code[head..start].trim().strip_prefix("let "))
            .map(|rest| ident(rest.strip_prefix("mut ").unwrap_or(rest)))
            .filter(|binding| !binding.is_empty());
        if let Some(binding) = binding {
            let later = format!("{binding} = {binding}.{PUSH}");
            let found = code[end..next].match_indices(later.as_str());
            pushes.extend(found.map(|(at, _)| end + at + later.len()));
        }
        let mut chain = Chain {
            line: code[..start].matches('\n').count() + 1,
            ..Chain::default()
        };
        for at in pushes {
            let name = ident(&code[at..]);
            let Some(made) = initializer(&code, name, at) else {
                chain.unnamed.push(name.to_string());
                continue;
            };
            if is_one_place(&made) {
                chain.one_place = true;
            } else if let Some(&structure) = (PAYLOAD.iter()).find(|s| made.starts_with(**s)) {
                chain.payload.push(structure);
            } else {
                chain.others.push(made);
            }
        }
        chains.push(chain);
    }
    chains
}

/// What the scan of `file`'s `text` finds: each chain that pushes a name no `let` before it
/// names, and each that pushes a payload's structure without the one place's flags, the chains
/// [`OUTSIDE`] lists for the file left out.
fn findings(file: &str, text: &str) -> Vec<String> {
    let found = chains(text).into_iter().filter_map(|chain| {
        let line = chain.line;
        if !chain.unnamed.is_empty() {
            let unnamed = &chain.unnamed;
            return Some(format!(
                "{file}:{line}: pushes {unnamed:?}, which no `let` before the push names"
            ));
        }
        let outside = (OUTSIDE.iter()).any(|&(f, s)| f == file && chain.payload == [s]);
        let missing = !chain.payload.is_empty() && !chain.one_place && !outside;
        missing.then(|| {
            let (payload, others) = (&chain.payload, &chain.others);
            format!("{file}:{line}: pushes {payload:?} with {others:?}, not `{ONE_PLACE}`'s flags")
        })
    });
    found.collect()
}

/// Every allocation of the runtime that imports a dma-buf or host memory, or that allocates
/// exportable memory, takes its allocate flags from the one place, `memory::payload_flags`, which
/// one product file defines; the scan sees such allocations in each file that makes them, and
/// the one import outside is where [`OUTSIDE`] says, once.
#[test]
fn every_import_and_export_takes_its_allocate_flags_from_the_one_place() {
    let sources = product_sources();
    let found: Vec<String> = (sources.iter())
        .flat_map(|(file, text)| findings(file, text))
        .collect();
    assert!(
        found.is_empty(),
        "allocations of a payload another allocation of the device may make or import, whose \
         allocate flags are not the one place's: {found:#?}"
    );
    let defined: Vec<&str> = (sources.iter())
        .filter(|(_, text)| code(text).contains("fn payload_flags("))
        .map(|(file, _)| file.as_str())
        .collect();
    assert_eq!(
        defined,
        ["memory.rs"],
        "the files that define the one place"
    );
    let text = |file: &str| {
        let (_, text) = (sources.iter())
            .find(|(label, _)| label == file)
            .unwrap_or_else(|| panic!("no product source {file}"));
        text
    };
    for file in ["import.rs", "texture.rs", "surface.rs", "memory.rs"] {
        let seen = chains(text(file))
            .iter()
            .any(|chain| !chain.payload.is_empty() && chain.one_place);
        assert!(seen, "{file}: the scan sees no import or export there");
    }
    for (file, structure) in OUTSIDE {
        let outside = chains(text(file))
            .iter()
            .filter(|chain| chain.payload == [structure] && !chain.one_place)
            .count();
        assert_eq!(outside, 1, "{file}: the chains of {structure} outside");
    }
}

/// The scan finds an import without flags, one with flags not the one place's, and an export
/// pushed after the chain's statement, each without the one place's flags; a pushed name no `let`
/// names; and it passes the one place's flags, a chain of no payload, a comment and the one
/// import outside in its own file alone.
#[test]
fn the_payload_flags_scan_finds_each_form() {
    let import = "let mut import = vk::ImportMemoryFdInfoKHR::default().fd(raw);\n\
                  let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);\n";
    let bare = format!(
        "{import}let info = vk::MemoryAllocateInfo::default()\n    \
         .allocation_size(len)\n    .push_next(&mut import)\n    .push_next(&mut dedicated);\n"
    );
    assert_eq!(
        chains(&bare),
        [Chain {
            line: 3,
            payload: vec!["vk::ImportMemoryFdInfoKHR::"],
            one_place: false,
            others: vec!["vk::MemoryDedicatedAllocateInfo::default().image(image)".into()],
            unnamed: vec![],
        }]
    );
    assert_eq!(findings("a.rs", &bare).len(), 1, "an import without flags");
    let flags = "let mut flags = vk::MemoryAllocateFlagsInfo::default()\n    \
                 .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);\n";
    let inline = format!(
        "{import}{flags}let info = vk::MemoryAllocateInfo::default()\n    \
         .push_next(&mut import)\n    .push_next(&mut flags);\n"
    );
    assert_eq!(findings("a.rs", &inline).len(), 1, "flags of another place");
    let host = "let mut import = vk::ImportMemoryHostPointerInfoEXT::default();\n\
                let mut flags = memory::payload_flags();\n\
                let info = vk::MemoryAllocateInfo::default()\n    .push_next(&mut import)\n    \
                .push_next(&mut flags);\n";
    assert!(findings("a.rs", host).is_empty(), "the one place's flags");
    let in_memory = host.replace("memory::payload_flags()", "payload_flags()");
    assert!(
        findings("memory.rs", &in_memory).is_empty(),
        "the one place, called in its file"
    );
    let later = "let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(h);\n\
                 let mut info = vk::MemoryAllocateInfo::default().allocation_size(len);\n\
                 if exported {\n    info = info.push_next(&mut export);\n}\n";
    let pushed_later = chains(later);
    assert_eq!(pushed_later[0].payload, ["vk::ExportMemoryAllocateInfo::"]);
    assert_eq!(findings("a.rs", later).len(), 1, "an export pushed later");
    let own = format!(
        "{flags}let allocate = vk::MemoryAllocateInfo::default()\n    \
         .push_next(&mut flags);\n"
    );
    assert!(findings("a.rs", &own).is_empty(), "a chain of no payload");
    let unnamed = "fn f(import: &mut vk::ImportMemoryFdInfoKHR<'_>) {\n    \
                   let info = vk::MemoryAllocateInfo::default().push_next(&mut import);\n}\n";
    assert_eq!(chains(unnamed)[0].unnamed, ["import"]);
    assert_eq!(
        findings("a.rs", unnamed).len(),
        1,
        "a pushed name of no `let`"
    );
    assert!(chains("// vk::MemoryAllocateInfo::default()\n").is_empty());
    let win32 = "let mut import = vk::ImportMemoryWin32HandleInfoKHR::default().handle(raw);\n\
                 let allocate = vk::MemoryAllocateInfo::default().push_next(&mut import);\n";
    assert!(
        findings("d3d11.rs", win32).is_empty(),
        "the one import outside"
    );
    assert_eq!(
        findings("a.rs", win32).len(),
        1,
        "a Windows import elsewhere"
    );
}
