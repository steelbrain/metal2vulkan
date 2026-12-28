//! `scripts/metal-stand-ins` against what Apple's toolchain writes, off the Mac.
//!
//! The library `metallib` writes is read with the translator's own container reader, its functions'
//! tags are compared with those Apple's linker wrote for the same fixture
//! (`fixtures/public/reflection/metallib-tags.txt`), and its bytes with the ones the tests' own
//! writer ([`metal2vulkan_devtools::metallib`]) lays out from the same functions. No Metal runs it.
//!
//! AIR is LLVM 14's bitcode. Where `LLVM14_BIN` names that release's programs, the scripts take the
//! text a Mac gives them; without it, the same fixtures' text for a current LLVM goes through the
//! host's own, which holds everything but the bitcode's form.

// `metal-as` is a shell script.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use metal2vulkan_air::budget::{Budget, Meter};
use metal2vulkan_air::container::{self, Library, LibraryFunction};
use metal2vulkan_devtools::metallib::{metallib, MtlbFunction};
use metal2vulkan_devtools::scratch::Owned;

/// The function tags compared, in the order the list of Apple's names them.
const TAGS: [&str; 5] = ["TYPE", "TESS", "CNST", "VATT", "VATY"];

/// Run a stand-in as the Metal side does, with `llvm` as LLVM 14's directory.
fn stand_in(tool: &str, llvm: &Path, input: &Path, output: &Path) -> Result<(), String> {
    let script = metal2vulkan_devtools::workspace_dir()
        .join("scripts/metal-stand-ins")
        .join(tool);
    let ran = Command::new(&script)
        .env("LLVM14_BIN", llvm)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .args([input, "-o".as_ref(), output])
        .output()
        .unwrap_or_else(|error| panic!("{}: {error}", script.display()));
    if ran.status.success() {
        return Ok(());
    }
    Err(format!("{tool}: {}", String::from_utf8_lossy(&ran.stderr)))
}

/// Apple's functions of each fixture, in its library's order: `NAME TYPE=.. CNST=..`.
fn apples() -> BTreeMap<String, Vec<String>> {
    let path = metal2vulkan_devtools::fixtures_dir().join("reflection/metallib-tags.txt");
    let text = std::fs::read_to_string(&path).expect("Apple's tags");
    let mut fixtures = BTreeMap::<String, Vec<String>>::new();
    let mut fixture = String::new();
    for line in text.lines() {
        if let Some(name) = line.strip_prefix("== ") {
            fixture = name.to_owned();
        } else if let Some(function) = line.strip_prefix("function ") {
            // `RFLT`, which `metallib` does not write, is the one other tag.
            let kept: Vec<&str> = (function.split(' '))
                .filter(|word| *word != "other=RFLT")
                .collect();
            fixtures
                .entry(fixture.clone())
                .or_default()
                .push(kept.join(" "));
        }
    }
    fixtures
}

/// The function tags of `library`'s bytes that no reader interprets, by position: its function list
/// and its public metadata, each tag's bytes.
fn tags(library: &[u8]) -> Vec<BTreeMap<String, Vec<u8>>> {
    let word = |at: usize| u32::from_le_bytes(library[at..at + 4].try_into().expect("4")) as usize;
    let long = |at: usize| u64::from_le_bytes(library[at..at + 8].try_into().expect("8")) as usize;
    let list = |mut at: usize| {
        let mut found = BTreeMap::new();
        while &library[at..at + 4] != b"ENDT" {
            let size = usize::from(library[at + 4]) | usize::from(library[at + 5]) << 8;
            let name = String::from_utf8(library[at..at + 4].to_vec()).expect("a tag's name");
            found.insert(name, library[at + 6..at + 6 + size].to_vec());
            at += 6 + size;
        }
        found
    };
    let (functions, public) = (long(24), long(40));
    let mut at = functions + 4;
    (0..word(functions))
        .map(|_| {
            let mut found = list(at + 4);
            at += word(at);
            let record = u64::from_le_bytes(found["OFFT"][..8].try_into().expect("8")) as usize;
            found.extend(list(public + record + 4));
            found
        })
        .collect()
}

/// `function` as the tests' own writer takes it.
fn written<'a>(
    function: &LibraryFunction<'a>,
    tags: &BTreeMap<String, Vec<u8>>,
) -> MtlbFunction<'a> {
    let kept = |names: &[&str]| {
        (names.iter())
            .filter_map(|name| {
                let fourcc = name.as_bytes().try_into().expect("a fourcc");
                Some((fourcc, tags.get(*name)?.clone()))
            })
            .collect()
    };
    MtlbFunction {
        name: function.name,
        type_code: tags["TYPE"][0],
        bitcode: function.bitcode.to_vec(),
        constants: Vec::new(),
        public: kept(&["CNST", "VATT", "VATY"]),
        tags: kept(&["TESS", "LAYR"]),
    }
}

/// Hold the library the stand-ins, on `llvm`, make of the fixture `name`'s text `form`, or say what
/// is wrong with it.
fn holds(name: &str, form: &str, llvm: &Path, apple: &[String]) -> Result<(), String> {
    let scratch = Owned::made("metal-stand-ins").expect("a scratch directory");
    let text = metal2vulkan_devtools::fixtures_dir().join(format!("reflection/{name}.{form}"));
    let (air, output) = (
        scratch.path().join("in.air"),
        scratch.path().join("out.metallib"),
    );
    stand_in("metal-as", llvm, &text, &air)?;
    stand_in("metallib", llvm, &air, &output)?;
    let bytes = std::fs::read(&output).expect("the library");
    let read = match container::parse(&bytes) {
        Ok(Library::Metallib(read)) => read,
        other => return Err(format!("no metallib our reader takes: {other:?}")),
    };
    let tags = tags(&bytes);
    let hex = |bytes: &[u8]| -> String { bytes.iter().map(|byte| format!("{byte:02x}")).collect() };
    let ours: Vec<String> = (read.functions.iter().zip(&tags))
        .map(|(function, tags)| {
            let kept =
                (TAGS.iter()).filter_map(|tag| Some(format!(" {tag}={}", hex(tags.get(*tag)?))));
            format!("{}{}", function.name, kept.collect::<String>())
        })
        .collect();
    if ours != apple {
        return Err(format!("lists {ours:#?}\nwhere Apple's lists {apple:#?}"));
    }
    for function in &read.functions {
        let wrong = |why: String| format!("{}: {why}", function.name);
        let versions = (function.air_version, function.language_version);
        if versions != ((2, 8), (4, 0)) {
            return Err(wrong(format!("its versions are {versions:?}")));
        }
        // One entry point of the stage the library states, and the constants its AIR declares. A
        // visible function is no entry point.
        let mut meter = Meter::new(&Budget::standard());
        let mut air = metal2vulkan_air::decode(function.bitcode, &mut meter)
            .map_err(|error| wrong(format!("its bitcode: {error:?}")))?;
        if function.stage != container::FunctionStage::Visible {
            (air.abi)
                .check_container(&air.module, function, &mut meter)
                .map_err(|error| wrong(format!("{error:?}")))?;
        } else if !air.abi.entries.is_empty() {
            return Err(wrong("its module has an entry point".to_owned()));
        }
    }
    let functions: Vec<MtlbFunction<'_>> = (read.functions.iter().zip(&tags))
        .map(|(function, tags)| written(function, tags))
        .collect();
    if metallib(&functions) != bytes {
        return Err("the two writers' bytes differ".to_owned());
    }
    Ok(())
}

/// The functions of the library the stand-ins, on `llvm`, make of a module compiled with debug
/// information, whose lists name nodes that are no lists: each decodes.
fn debug_information(form: &str, llvm: &Path) {
    let scratch = Owned::made("metal-stand-ins-debug").expect("a scratch directory");
    let text =
        metal2vulkan_devtools::fixtures_dir().join(format!("debug_info/debug_locals_g.{form}"));
    let (air, output) = (
        scratch.path().join("in.air"),
        scratch.path().join("out.metallib"),
    );
    stand_in("metal-as", llvm, &text, &air).expect("the module");
    stand_in("metallib", llvm, &air, &output).expect("the library");
    let bytes = std::fs::read(&output).expect("the library");
    let Ok(Library::Metallib(read)) = container::parse(&bytes) else {
        panic!("no metallib our reader takes");
    };
    assert_eq!(
        read.functions.len(),
        3,
        "a kernel, a vertex and a fragment function"
    );
    for function in &read.functions {
        let mut meter = Meter::new(&Budget::standard());
        metal2vulkan_air::decode(function.bitcode, &mut meter)
            .unwrap_or_else(|error| panic!("{}: {error:?}", function.name));
    }
}

/// Hold every fixture Apple's tags are listed for that has a text of the module.
fn hold_all(form: &str, llvm: &Path) {
    let (mut functions, mut wrong) = (0, Vec::new());
    for (name, apple) in apples() {
        // One of them is Metal source alone.
        if name != "function_types" {
            functions += apple.len();
            wrong.extend(
                (holds(&name, form, llvm, &apple).err()).map(|why| format!("{name}: {why}")),
            );
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n\n"));
    assert_eq!(functions, 74, "functions held");
}

/// The directory of the host's LLVM, beside whose `llvm-as` the other two programs the stand-ins run
/// lie, or what this host lacks of them and of Python.
fn host_llvm() -> Result<PathBuf, &'static str> {
    let python = Command::new("python3").arg("--version").output();
    if !python.is_ok_and(|ran| ran.status.success()) {
        return Err("no python3 runs here");
    }
    let program = metal2vulkan_devtools::tools::resolve("llvm-as");
    let search = std::env::var_os("PATH").unwrap_or_default();
    (program.parent().into_iter().map(Path::to_path_buf))
        .chain(std::env::split_paths(&search))
        .find(|dir| {
            ["llvm-as", "llvm-dis", "opt"].map(|tool| dir.join(tool).is_file()) == [true; 3]
        })
        .ok_or("no directory here holds llvm-as, llvm-dis and opt")
}

#[test]
fn the_library_a_stand_in_writes_is_the_one_apple_s_linker_describes() {
    match host_llvm() {
        Ok(llvm) => {
            hold_all("ll", &llvm);
            debug_information("ll", &llvm);
        }
        Err(lacks) => eprintln!("SKIPPED the stand-ins on the host's LLVM: {lacks}"),
    }
}

#[test]
fn llvm_14_writes_the_same_library_of_the_text_a_mac_gives_it() {
    let Some(llvm) = std::env::var_os("LLVM14_BIN") else {
        eprintln!(
            "SKIPPED the stand-ins on LLVM 14: LLVM14_BIN names no directory of its programs"
        );
        return;
    };
    hold_all("air.ll", Path::new(&llvm));
    debug_information("air.ll", Path::new(&llvm));
}
