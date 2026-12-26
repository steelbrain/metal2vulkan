//! The typed-pointer texts of `fixtures/public/*.ll` this writer made.
//!
//! Metal's assembler reads typed pointers alone. A fixture of `engine/` has its `.air.ll` from
//! Apple's compiler (`scripts/regen-air-fixtures`); one beside `engine/` was committed as its `.ll`
//! alone, and its `.air.ll` is the writer's spelling of that module, so no toolchain of another
//! day changes what the fixture computes. The first line of each says so ([`HEAD`]).

use super::{decode_as_written, write_decoded};
use metal2vulkan_air::budget::{Budget, Meter};
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};
use std::path::{Path, PathBuf};

/// The first line of a typed text this writer made.
const HEAD: &str = "; The typed-pointer spelling of the .ll beside this file, by \
                    metal2vulkan-validation's air_writer.\n";

/// Every `.ll` beside `engine/`, with its typed text's path.
fn fixtures() -> Vec<(PathBuf, PathBuf)> {
    let mut found: Vec<PathBuf> = (std::fs::read_dir(fixtures_dir()).unwrap())
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            name.ends_with(".ll") && !name.ends_with(".air.ll")
        })
        .collect();
    found.sort();
    (found.into_iter())
        .map(|ll| {
            let typed = ll.with_extension("air.ll");
            (ll, typed)
        })
        .collect()
}

fn typed(ll: &Path) -> Result<String, String> {
    let bitcode = llvm_assemble(ll);
    let decoded = decode_as_written(&bitcode, &mut Meter::new(&Budget::standard()))
        .map_err(|error| error.to_string())?;
    let text = write_decoded(&decoded).map_err(|error| error.to_string())?;
    Ok(format!("{HEAD}{}", as_metal_takes_it(&text)))
}

/// The data layout Metal's compiler states, taken for a module that states its byte order alone.
const LAYOUT: &str = "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-\
                      i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-\
                      v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-\
                      v512:512:512-v1024:1024:1024-n8:16:32\"\n";

/// `text` as Metal's assembler and `metallib` take it: a target of Metal's own (macOS 26's for a
/// module of none), that target's AIR version, a language version, and no declaration of a
/// lifetime marker, whose name without a pointee ends `metal-as`. Decode has dropped its calls.
fn as_metal_takes_it(text: &str) -> String {
    const TARGET: &str = "target triple = \"air64_v28-apple-macosx26.0.0\"\n";
    let without = !text.contains("\ntarget triple = ");
    let mut text: String = (text.lines())
        .filter(|line| !(line.starts_with("declare ") && line.contains("@\"llvm.lifetime.")))
        .map(|line| match line {
            "target datalayout = \"e\"" if without => format!("{LAYOUT}{TARGET}"),
            "target datalayout = \"e\"" => LAYOUT.to_owned(),
            _ if line.starts_with("target triple = \"spirv-") => TARGET.to_owned(),
            _ => format!("{line}\n"),
        })
        .collect();
    let release = text.split_once("-macosx").map(|(_, rest)| rest);
    let release = release.and_then(|rest| rest.split_once('.')?.0.parse::<u32>().ok());
    let (minor, language) = match release {
        Some(release @ 11..=13) => (release - 8, (2, release - 8)),
        Some(release @ 14..=15) => (release - 8, (3, release - 13)),
        _ => (8, (4, 0)),
    };
    let version = format!("!{{i32 2, i32 {minor}, i32 0}}");
    text = named(&text, "air.version", &version, true);
    let language = format!(
        "!{{!\"Metal\", i32 {}, i32 {}, i32 0}}",
        language.0, language.1
    );
    named(&text, "air.language_version", &language, false)
}

/// `text` whose named node `name` holds one node of the text `value`: added where there is none,
/// and taken over the node it holds where `over`.
fn named(text: &str, name: &str, value: &str, over: bool) -> String {
    let stated = (text.lines()).find_map(|line| line.strip_prefix(&format!("!{name} = !{{")));
    let Some(node) = stated.and_then(|node| node.strip_suffix('}')) else {
        let nodes = text.lines().filter_map(|line| {
            let (node, _) = line.strip_prefix('!')?.split_once(" = ")?;
            node.parse::<u32>().ok()
        });
        let node = nodes.max().map_or(0, |last| last + 1);
        return format!("{text}!{name} = !{{!{node}}}\n!{node} = {value}\n");
    };
    let begins = format!("{node} = ");
    (text.lines())
        .map(|line| match over && line.starts_with(&begins) {
            true => format!("{begins}{value}\n"),
            false => format!("{line}\n"),
        })
        .collect()
}

#[test]
fn each_typed_text_the_writer_made_is_its_fixtures() {
    let mut checked = 0;
    for (ll, at) in fixtures() {
        match std::fs::read_to_string(&at) {
            Ok(held) if held.starts_with(HEAD) => {
                checked += 1;
                let now = typed(&ll).unwrap_or_else(|why| panic!("{}: {why}", ll.display()));
                assert!(held == now, "{} is stale: {WRITE}", at.display());
            }
            _ => {}
        }
    }
    assert!(checked > 0, "no typed text of the writer's is committed");
}

const WRITE: &str = "cargo nextest run -p metal2vulkan-validation --all-features --run-ignored \
                     ignored-only write_the_typed_texts";

/// The fixtures beside `engine/` with no typed text: each reads or writes one address as two types,
/// with no cast between them the writer could take a pointer's type from.
const UNTYPED: [&str; 3] = [
    "kernel_buffer_spaces_from_pointer_types.ll",
    "vertex_fetch_buffer_without_address_space.ll",
    "vertex_patch_input_user_key.ll",
];

/// Writes the typed text of each fixture beside `engine/` that has none but the writer's.
#[test]
#[ignore = "writes fixtures"]
fn write_the_typed_texts() {
    let mut refused = Vec::new();
    for (ll, at) in fixtures() {
        if std::fs::read_to_string(&at).is_ok_and(|held| !held.starts_with(HEAD)) {
            continue;
        }
        match typed(&ll) {
            Ok(text) => std::fs::write(&at, text).unwrap(),
            Err(why) => refused.push((ll.file_name().unwrap().to_owned(), why)),
        }
    }
    let names: Vec<_> = refused.iter().map(|(name, _)| name.as_os_str()).collect();
    assert_eq!(names, UNTYPED, "{refused:#?}");
}
