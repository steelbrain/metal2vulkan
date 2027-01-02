//! The border, the names and the header's layout, from inside.

use std::collections::BTreeSet;
use std::mem::{offset_of, size_of};
use std::process::Command;

use translator::cache::ArtifactError;
use translator::device::{DeviceDescription, VkFeature};
use translator::error::{BudgetExceeded, Error};

use crate::border::{answer, create, destroy, fill, read, take, M2VString, Sized32};
use crate::error::{m2v_error_destroy, m2v_error_message, m2v_error_status, Fault, M2VError};
use crate::extensions::{extension_name, extension_of, feature_name, feature_of, EXTENSIONS};
use crate::numbers::*;
use crate::pipeline::M2VPipelineReach;

/// A structure's name, size and members with their offsets, the members by their names in C.
type Layout = (&'static str, usize, Vec<(&'static str, usize)>);

/// Each structure of the header, as Rust lays it out.
macro_rules! layouts {
    ($($module:ident::$name:ident { $($field:ident $c:literal,)* })*) => {
        fn layouts() -> Vec<Layout> {
            vec![$((
                stringify!($name),
                size_of::<crate::$module::$name>(),
                vec![$(($c, offset_of!(crate::$module::$name, $field)),)*],
            ),)*]
        }
    };
}

include!("tests/layouts.rs");

/// The crate's directory, where the test runner says it is.
fn crate_dir() -> std::path::PathBuf {
    std::env::var_os("CARGO_MANIFEST_DIR")
        .expect("the test runner's CARGO_MANIFEST_DIR")
        .into()
}

/// A C compiler and Rust agree on every structure of the header: its size, and each member's offset.
#[test]
fn the_header_s_structures_are_laid_out_as_rust_s() {
    let layouts = layouts();
    let mut source =
        String::from("#include <metal2vulkan.h>\n#include <stdio.h>\nint main(void) {\n");
    let mut expected = String::new();
    for (name, size, members) in &layouts {
        source += &format!("    printf(\"{name} %zu\\n\", sizeof({name}));\n");
        expected += &format!("{name} {size}\n");
        for (member, offset) in members {
            source +=
                &format!("    printf(\"{name}.{member} %zu\\n\", offsetof({name}, {member}));\n");
            expected += &format!("{name}.{member} {offset}\n");
        }
    }
    source += "    return 0;\n}\n";
    let scratch = metal2vulkan_devtools::scratch::Owned::made("capi-layout").unwrap();
    let (file, program) = (
        scratch.path().join("layout.c"),
        scratch.path().join("layout"),
    );
    std::fs::write(&file, source).unwrap();
    let compiled = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-std=c99", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(crate_dir().join("include"))
        .arg(&file)
        .arg("-o")
        .arg(&program)
        .output()
        .expect("a C compiler (CC, or cc on PATH)");
    assert!(
        compiled.status.success(),
        "{}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let run = Command::new(&program).output().unwrap();
    assert!(layouts.len() > 20, "{} structures", layouts.len());
    assert_eq!(String::from_utf8(run.stdout).unwrap(), expected);
}

/// The header, the layouts above and the coverage page are what `header.py` derives.
#[test]
fn the_header_is_of_these_sources() {
    let root = crate_dir().join("../..");
    let run = Command::new("python3")
        .arg(root.join("scripts/capi-header/header.py"))
        .arg("--check")
        .output()
        .expect("python3");
    assert!(
        run.status.success(),
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

/// How much of the translator C does not reach. Lower it with the page; it never rises but for an
/// item new to the translator, whose commit says why C does without.
const NOT_REACHED: usize = 1212;

#[test]
fn the_c_interface_reaches_no_less_than_it_did() {
    let page = std::fs::read_to_string(crate_dir().join("../../docs/C-API-COVERAGE.md")).unwrap();
    let count = (page.lines()).find_map(|line| line.split_once(" items, "));
    assert_eq!(
        count.map(|(count, _)| count),
        Some(&*NOT_REACHED.to_string())
    );
}

/// Each extension's name reads back as its extension, by the translator's own reading of names.
#[test]
fn every_extension_has_vulkan_s_name() {
    for (extension, name) in EXTENSIONS {
        let name = name.to_str().unwrap();
        let json = format!(
            r#"{{"capabilities":{{"a":{{"extensions":{{"{name}":1}},"features":{{}},"properties":{{"VkPhysicalDeviceProperties":{{"apiVersion":4206592}}}}}}}},"profiles":{{"P":{{"api-version":"1.3.0","capabilities":["a"]}}}}}}"#
        );
        let read = DeviceDescription::from_khronos_json(&json, None).unwrap();
        assert_eq!(
            read.extensions.iter().copied().collect::<Vec<_>>(),
            [extension],
            "{name}"
        );
        assert_eq!(extension_of(name), Some(extension));
        assert_eq!(extension_name(extension).unwrap().to_str(), Ok(name));
    }
    let names: BTreeSet<_> = EXTENSIONS.iter().map(|(_, name)| name).collect();
    assert_eq!(names.len(), EXTENSIONS.len());
}

#[test]
fn every_feature_reads_back_by_its_name() {
    for feature in VkFeature::ALL {
        assert_eq!(feature_of(&feature_name(*feature)), Some(*feature));
    }
    assert_eq!(feature_name(VkFeature::ShaderInt64), "shaderInt64");
    assert_eq!(feature_of("noSuchFeature"), None);
}

/// Each fault has the status the header names, and its object says so in words. The C programs meet
/// those an input can cause; an internal fault and a panic none can.
#[test]
fn every_fault_has_its_status_and_words() {
    let faults = [
        (
            M2V_STATUS_BUDGET,
            Fault::from(Error::Budget(BudgetExceeded::Time)),
        ),
        (M2V_STATUS_CANCELLED, Fault::from(Error::Cancelled)),
        (
            M2V_STATUS_INVALID_ARTIFACT,
            Fault::from(ArtifactError::Corrupt),
        ),
        (M2V_STATUS_INVALID_ARGUMENT, Fault::argument("an argument")),
        (M2V_STATUS_PANIC, Fault::Panic("a panic".to_owned())),
    ];
    for (status, fault) in faults {
        let mut error: *mut M2VError = std::ptr::null_mut();
        // SAFETY: `error` is a pointer of this frame's.
        let got = unsafe { answer(&raw mut error, || Err(fault)) };
        assert_eq!(got, status);
        // SAFETY: the object `answer` gave, until it is destroyed.
        unsafe {
            assert_eq!(m2v_error_status(error), status);
            assert!(m2v_error_message(error).size > 0);
            m2v_error_destroy(error);
        }
    }
}

/// A panic ends the call, not the program, and leaves `out` as it was.
#[test]
fn a_panic_stops_at_the_border() {
    let mut out: *mut u32 = std::ptr::null_mut();
    let mut error: *mut M2VError = std::ptr::null_mut();
    let text: M2VString;
    // SAFETY: pointers of this frame's, and the object `create` gave.
    unsafe {
        let status = create(&raw mut out, &raw mut error, || -> Result<u32, Fault> {
            panic!("{} words", 2)
        });
        assert_eq!(status, M2V_STATUS_PANIC);
        text = m2v_error_message(error);
        assert!(text.read("message").unwrap().ends_with("own: 2 words"));
        m2v_error_destroy(error);
        assert_eq!(
            read(&raw const status, 7, |_| -> i32 { panic!("again") }),
            7
        );
    }
    assert!(out.is_null());
}

/// An object is made once and destroyed once, by its own drop.
#[test]
fn an_object_lives_from_create_to_destroy() {
    let held = std::rc::Rc::new(());
    let mut out: *mut std::rc::Rc<()> = std::ptr::null_mut();
    // SAFETY: a pointer of this frame's, and the object it is given.
    unsafe {
        let status = create(&raw mut out, std::ptr::null_mut(), || Ok(held.clone()));
        assert_eq!(status, M2V_STATUS_OK);
        assert_eq!(std::rc::Rc::strong_count(&held), 2);
        destroy(out);
        destroy(std::ptr::null_mut::<u32>());
    }
    assert_eq!(std::rc::Rc::strong_count(&held), 1);
}

/// Two versions of a structure, the later with a member more.
#[repr(C)]
#[derive(Clone, Copy)]
struct Later {
    struct_size: u32,
    first: u32,
    second: u64,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers.
unsafe impl Sized32 for Later {
    const LEAST: usize = 8;
}

#[test]
fn a_structure_is_read_and_written_as_far_as_its_caller_knows_it() {
    let whole = Later {
        struct_size: 16,
        first: 1,
        second: 2,
    };
    // SAFETY: structures of this frame's, whose sizes are no larger than they.
    unsafe {
        // A program of the earlier version: what lies behind its structure is not touched.
        let mut earlier = Later {
            struct_size: 8,
            first: 9,
            second: 9,
        };
        let read = take(&raw const earlier, "it").unwrap();
        assert_eq!((read.first, read.second), (9, 0));
        fill(&raw mut earlier, whole, "it").unwrap();
        assert_eq!(
            (earlier.struct_size, earlier.first, earlier.second),
            (8, 1, 9)
        );
        // One of a version later than the library's: its member is zero, or refused.
        let mut later = [whole; 2];
        later[0].struct_size = 32;
        fill(&raw mut later[0], whole, "it").unwrap_or_else(|_| panic!("a later size"));
        assert_eq!((later[0].struct_size, later[0].second), (32, 2));
        assert_eq!(
            (later[1].struct_size, later[1].first, later[1].second),
            (0, 0, 0)
        );
        assert!(take(&raw const later[0], "it").is_ok());
        later[1].second = 1;
        assert!(take(&raw const later[0], "it").is_err());
        let mut small = whole;
        small.struct_size = 4;
        assert!(take(&raw const small, "it").is_err());
        assert!(fill(&raw mut small, whole, "it").is_err());
        assert!(fill(std::ptr::null_mut(), whole, "it").is_err());
    }
    assert_eq!(size_of::<M2VPipelineReach>() % 4, 0);
}

/// The library's version is the header's, packed as Vulkan packs one.
#[test]
fn the_version_is_the_package_s() {
    let version = crate::version::m2v_version();
    let words = format!(
        "{}.{}.{}",
        version >> 22,
        (version >> 12) & 0x3ff,
        version & 0xfff
    );
    assert_eq!(words, env!("CARGO_PKG_VERSION"));
}
